#!/usr/bin/env bash
# lean_check.sh — fast iteration check for a work-in-progress Lean file.
# NOT the final gate (that is verify.sh). Adapted from the Apache-2.0 lean-open-problems tools.
#
#   lean_check.sh <file.lean>   prints errors and sorry warnings; exit 0 iff it compiles
#
# `sorry` is allowed here so proofs can be built incrementally; the SUMMARY line counts them.
# Env:
#   LEAN_PROJECT   Lake project providing Mathlib (default: $SWARM_HOME/formal-conjectures)
#   LEAN_TIMEOUT   seconds (default 900)       LEAN_LINES   max output lines (default 80)
set -uo pipefail
export PATH="$HOME/.elan/bin:$PATH"
SWARM_HOME="${SWARM_HOME:-$HOME/lean-agent-swarm}"
PROJECT="${LEAN_PROJECT:-$SWARM_HOME/formal-conjectures}"
F="$(realpath "$1")"; D="$(dirname "$F")"
cd "$PROJECT" || { echo "LEAN_PROJECT not found: $PROJECT"; exit 2; }
OUT="$(timeout "${LEAN_TIMEOUT:-900}" lake env lean --root="$D" "$F" 2>&1)"; RC=$?
echo "$OUT" | grep -v "^$\|warning: This file has no module docstring\|Note: This linter can be disabled" | head -"${LEAN_LINES:-80}"
ERR=$(echo "$OUT" | grep -cE "^[^ ]+:[0-9]+:[0-9]+: error")
SORRY=$(echo "$OUT" | grep -c "declaration uses .sorry.")
[ $RC -eq 124 ] && echo "TIMEOUT after ${LEAN_TIMEOUT:-900}s"
echo "SUMMARY: file=$(basename "$F") secs=$SECONDS exit=$RC errors=$ERR sorry_decls=$SORRY"
exit $RC
