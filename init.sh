#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"

# A skipped check and a passing check both exit 0 by default, which is how a
# green run ends up meaning "not installed". Set JYNUU_REQUIRE_UI=1 when the
# run has to prove the UI compiled.
UI_REQUIRED="${JYNUU_REQUIRE_UI:-0}"

echo "=== Harness Initialization ==="

echo "=== cargo test --workspace ==="
cargo test --workspace

echo "=== cargo check --workspace ==="
cargo check --workspace

echo "=== UI check (optional: needs the wasm32 target) ==="
if rustup target list --installed 2>/dev/null | grep -q wasm32-unknown-unknown; then
  (cd ui && cargo check --target wasm32-unknown-unknown)
else
  echo "skipped: wasm32-unknown-unknown is not installed"
  echo "  rustup target add wasm32-unknown-unknown"
  if [ "$UI_REQUIRED" = "1" ]; then
    echo "JYNUU_REQUIRE_UI=1, so a skipped UI check is a failure"
    exit 1
  fi
fi

echo "=== UI tests (native; the crate compiles for the host too) ==="
# The UI is a separate workspace, so `cargo test --workspace` above never
# reached it and the whole frontend had no tests at all. These run natively:
# the reducer and the markdown rules are plain functions.
(cd ui && cargo test)

echo "=== UI build (optional: needs trunk) ==="
if command -v trunk >/dev/null 2>&1; then
  (cd ui && trunk build --release)
else
  echo "skipped: trunk is not installed"
  echo "  cargo install trunk --locked"
  if [ "$UI_REQUIRED" = "1" ]; then
    echo "JYNUU_REQUIRE_UI=1, so a skipped UI build is a failure"
    exit 1
  fi
fi

echo "=== Verification Complete ==="
echo ""
echo "Next steps:"
echo "1. Read feature_list.json to see current feature state"
echo "2. Pick ONE unfinished feature to work on"
echo "3. Implement only that feature"
echo "4. Re-run verification before claiming done"
