#!/usr/bin/env bash
# bootstrap.sh — prepare a fresh Linux node (e.g. a VESSL Cloud CPU workspace) for Lean 4 work.
#
# Installs: elan + a pinned Lean toolchain, a pinned checkout of
# google-deepmind/formal-conjectures, its prebuilt Mathlib cache (`lake exe cache get`),
# and (if available) bubblewrap for sandboxing agent processes.
#
# Usage:   bash bootstrap.sh
# Env (all optional):
#   SWARM_HOME     where everything lives            (default: $HOME/lean-agent-swarm)
#   LEAN_VERSION   toolchain tag                     (default: v4.33.1)
#   FC_COMMIT      formal-conjectures commit to pin  (default: 9097e2f — the same pin
#                  lefttosolve.com uses; change it only if you know why)
#   FC_URL         formal-conjectures git URL        (default: the upstream GitHub repo)
#   ELAN_SHA256    expected sha256 of the elan release tarball. If set, the download is
#                  verified and the script aborts on mismatch. If empty, the computed hash
#                  is printed so you can pin it for your next run.
set -euo pipefail

SWARM_HOME="${SWARM_HOME:-$HOME/lean-agent-swarm}"
LEAN_VERSION="${LEAN_VERSION:-v4.33.1}"
FC_COMMIT="${FC_COMMIT:-9097e2f}"
FC_URL="${FC_URL:-https://github.com/google-deepmind/formal-conjectures.git}"
ELAN_SHA256="${ELAN_SHA256:-}"
ELAN_URL="https://github.com/leanprover/elan/releases/latest/download/elan-x86_64-unknown-linux-gnu.tar.gz"

SUDO=""
if [ "$(id -u)" -ne 0 ] && command -v sudo >/dev/null 2>&1; then SUDO="sudo"; fi

echo "[bootstrap] system packages"
if command -v apt-get >/dev/null 2>&1; then
  $SUDO apt-get update -qq
  $SUDO apt-get install -y -qq git curl ca-certificates rsync python3 >/dev/null
  # bubblewrap is optional: a sandbox your agent CLI may use. Not fatal if missing.
  $SUDO apt-get install -y -qq bubblewrap >/dev/null 2>&1 || echo "[bootstrap] bubblewrap not installed (optional)"
else
  echo "[bootstrap] apt-get not found; make sure git, curl, python3 and rsync are installed"
fi

echo "[bootstrap] elan"
export PATH="$HOME/.elan/bin:$PATH"
if ! command -v elan >/dev/null 2>&1; then
  stage="$(mktemp -d)"
  trap 'rm -rf "$stage"' EXIT
  curl -fsSL --retry 3 "$ELAN_URL" -o "$stage/elan.tar.gz"
  actual="$(sha256sum "$stage/elan.tar.gz" | cut -d' ' -f1)"
  if [ -n "$ELAN_SHA256" ]; then
    [ "$actual" = "$ELAN_SHA256" ] || { echo "elan checksum mismatch: got $actual" >&2; exit 1; }
  else
    echo "[bootstrap] elan tarball sha256=$actual (set ELAN_SHA256 to pin it)"
  fi
  tar -xzf "$stage/elan.tar.gz" -C "$stage"
  "$stage/elan-init" -y --no-modify-path --default-toolchain "leanprover/lean4:$LEAN_VERSION"
fi
elan toolchain install "leanprover/lean4:$LEAN_VERSION"
elan default "leanprover/lean4:$LEAN_VERSION"

echo "[bootstrap] formal-conjectures @ $FC_COMMIT"
mkdir -p "$SWARM_HOME"
cd "$SWARM_HOME"
[ -d formal-conjectures/.git ] || git clone "$FC_URL" formal-conjectures
cd formal-conjectures
git fetch --quiet origin
git checkout --quiet "$FC_COMMIT"
want="leanprover/lean4:$LEAN_VERSION"
have="$(tr -d '[:space:]' < lean-toolchain)"
if [ "$have" != "$want" ]; then
  echo "[bootstrap] WARNING: repo lean-toolchain is '$have' but LEAN_VERSION gives '$want'." >&2
  echo "            Lean will follow the repo's file; set LEAN_VERSION to match to avoid a second install." >&2
fi

echo "[bootstrap] Mathlib cache"
lake exe cache get

echo "[bootstrap] versions"
lean --version
lake --version
command -v leanchecker >/dev/null && echo "leanchecker: found" || echo "leanchecker: not found (gate will skip kernel replay)"
command -v bwrap >/dev/null && bwrap --version || echo "bwrap: not installed"
echo "[bootstrap] done. LEAN_PROJECT=$SWARM_HOME/formal-conjectures"
