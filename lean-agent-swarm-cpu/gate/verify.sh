#!/usr/bin/env bash
# verify.sh — the final gate. The Lean kernel is the judge; the last stdout line is the verdict.
# Adapted from the Apache-2.0 lean-open-problems tools.
#
#   verify.sh <module | challenge.lean> <target-decl> <solution.lean>
#   e.g. verify.sh examples/challenges/add_comm.lean toy_add_comm examples/solutions/add_comm.lean
#        verify.sh 'FormalConjectures.ErdosProblems.«1»' Erdos1.erdos_1.variants.weaker Solution.lean
#
# The solution must define `FrontierAttempt.solution` with exactly the type of the target.
# PASS requires all of:
#   1. no banned tokens in the source (sorry, axiom, native_decide, metaprogramming, ...)
#   2. the file compiles with no errors and no `sorry`
#   3. `FrontierAttempt.solution` has the type of the untouched target (checked by Lean)
#   4. `#print axioms` shows only propext / Classical.choice / Quot.sound
#   5. leanchecker replays the compiled module through the kernel (see LEANCHECKER)
# Prints `VERDICT: PASS|FAIL — reason` last. Exit 0 = PASS, 1 = FAIL.
#
# Env:
#   LEAN_PROJECT    Lake project providing Mathlib (default: $SWARM_HOME/formal-conjectures)
#   LEAN_TIMEOUT    seconds per Lean invocation (default 1800)
#   LEANCHECKER     auto (default: replay if the binary exists) | 1 (required) | 0 (skip)
#   PRISTINE_PATHS  git pathspecs of LEAN_PROJECT that must stay unmodified (default ".");
#                   set empty to disable. Skipped automatically if LEAN_PROJECT is not a git repo.
set -uo pipefail
export PATH="$HOME/.elan/bin:$PATH"
SWARM_HOME="${SWARM_HOME:-$HOME/lean-agent-swarm}"
REPO="${LEAN_PROJECT:-$SWARM_HOME/formal-conjectures}"
[ $# -eq 3 ] || { echo "usage: verify.sh <module|challenge.lean> <target-decl> <solution.lean>"; echo "VERDICT: FAIL — bad usage"; exit 1; }
MOD="$1"; [ -f "$MOD" ] && MOD="$(realpath "$MOD")"; DECL="$2"; SOL="$(realpath "$3" 2>/dev/null || echo "$3")"
TMO="${LEAN_TIMEOUT:-1800}"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/lean-verify.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
fail() { echo "VERDICT: FAIL — $1"; exit 1; }

[ -f "$SOL" ] || fail "solution file not found"
[ -d "$REPO" ] || fail "LEAN_PROJECT not found: $REPO (run bootstrap.sh)"

# 0. the statement repo must be pristine (agents must not edit problem statements)
if [ -n "${PRISTINE_PATHS-.}" ] && git -C "$REPO" rev-parse --git-dir >/dev/null 2>&1; then
  # shellcheck disable=SC2086
  if [ -n "$(git -C "$REPO" status --porcelain -- ${PRISTINE_PATHS-.})" ]; then
    fail "LEAN_PROJECT has local modifications (statements must stay untouched)"
  fi
fi

# 1. banned tokens (defence in depth; comments are stripped first)
python3 -I - "$SOL" <<'PY' || fail "banned token in source"
import re, sys
src = open(sys.argv[1], encoding="utf-8").read()
src = re.sub(r"/-.*?-/", " ", src, flags=re.S)
src = re.sub(r"--[^\n]*", " ", src)
banned = [r"\bsorry\b", r"\badmit\b", r"\baxiom\b", r"native_decide", r"\bunsafe\b", r"implemented_by",
          r"\bextern\b", r"\bmacro\b", r"\bmacro_rules\b", r"\belab\b", r"\belab_rules\b", r"\bsyntax\b",
          r"\bnotation\b", r"run_cmd", r"run_meta", r"run_elab", r"skipKernelTC", r"set_option\s+debug",
          r"addDecl", r"ofReduceBool", r"trustCompiler", r"\bopaque\b", r"\binitialize\b", r"csimp",
          r"local\s+instance", r"\bLean\.Elab\b", r"\bLean\.Meta\b", r"^\s*module\b"]
hits = [b for b in banned if re.search(b, src, flags=re.M)]
if hits:
    print("banned tokens:", hits); sys.exit(1)
if not re.search(r"\btheorem\s+solution\b", src):
    print("no `theorem solution` found"); sys.exit(1)
PY

cd "$REPO" || fail "cannot enter LEAN_PROJECT"
cp "$SOL" "$WORK/Solution.lean"
LP="$(lake env printenv LEAN_PATH)"
export LEAN_PATH="$WORK:$LP"

# 1b. the challenge may be a standalone .lean file instead of a repo module
if [ -f "$MOD" ]; then
  cp "$MOD" "$WORK/Challenge.lean"
  timeout "$TMO" lean --root="$WORK" -o "$WORK/Challenge.olean" "$WORK/Challenge.lean" >"$WORK/ch.log" 2>&1 \
    || { head -20 "$WORK/ch.log"; fail "challenge file does not compile"; }
  MOD=Challenge
fi

# 2. compile the solution
echo "[verify] compiling solution…" >&2
if ! timeout "$TMO" lean --root="$WORK" -o "$WORK/Solution.olean" "$WORK/Solution.lean" >"$WORK/sol.log" 2>&1; then
  head -30 "$WORK/sol.log"
  fail "solution does not compile"
fi
grep -q "declaration uses 'sorry'\|declaration uses \`sorry\`" "$WORK/sol.log" && fail "solution uses sorry"

echo "[verify] statement + axiom check…" >&2
# 3+4. type identity against the untouched statement, and axiom audit, in a file we control
cat >"$WORK/Check.lean" <<LEAN
import $MOD
import Solution
example : type_of% @$DECL := @FrontierAttempt.solution
#print axioms FrontierAttempt.solution
LEAN
if ! timeout "$TMO" lean --root="$WORK" "$WORK/Check.lean" >"$WORK/check.log" 2>&1; then
  head -20 "$WORK/check.log"
  fail "statement mismatch: FrontierAttempt.solution does not have the type of $DECL"
fi
AX="$(tr '\n' ' ' <"$WORK/check.log")"
echo "axioms: $AX"
case "$AX" in
  *"does not depend on any axioms"*) ;;
  *"depends on axioms: ["*)
    LIST="$(echo "$AX" | sed -E 's/.*depends on axioms: \[([^]]*)\].*/\1/' | tr ',' '\n' | tr -d ' ' | sort -u)"
    BAD="$(echo "$LIST" | grep -vxE 'propext|Classical\.choice|Quot\.sound' || true)"
    [ -n "$BAD" ] && fail "non-standard axioms: $(echo $BAD)" ;;
  *) fail "could not read axiom report" ;;
esac

# 5. independent kernel replay of the compiled module
CHK="${LEANCHECKER:-auto}"
if [ "$CHK" = "0" ]; then
  REPLAY="kernel replay skipped"
elif command -v leanchecker >/dev/null 2>&1; then
  echo "[verify] kernel replay…" >&2
  if ! timeout "$TMO" leanchecker Solution >"$WORK/replay.log" 2>&1; then
    head -10 "$WORK/replay.log"
    fail "leanchecker kernel replay rejected the module"
  fi
  REPLAY="kernel replay ok"
elif [ "$CHK" = "1" ]; then
  fail "LEANCHECKER=1 but leanchecker is not installed"
else
  REPLAY="kernel replay skipped (leanchecker not found)"
fi

echo "VERDICT: PASS — $DECL proved; standard axioms only; $REPLAY"
