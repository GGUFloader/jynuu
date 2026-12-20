#!/usr/bin/env bash
# One-shot setup: everything the app needs that is not built from source.
#
# Running this leaves a tree that `./launch.sh` or `./scripts/dev.sh` can start
# with no further downloads: the Rust tools (trunk, plus cargo-tauri for
# packaging with --desktop), the wasm-opt trunk needs, a stock llama-server
# that can read the catalogue model, and that model in ./models. Each piece is
# owned by its own fetch script; this file only checks prerequisites and calls
# them in order, so a version or URL lives in one place.
#
# It is safe to re-run: every step is a no-op when its artifact is already in
# place. Pass --force to re-download, or the --skip-* switches to do part of it.
#
# Usage:
#   ./scripts/setup.sh                 # tools + wasm-opt + llama-server + model
#   ./scripts/setup.sh --desktop       # also install cargo-tauri (packaging)
#   ./scripts/setup.sh --cpu           # CPU llama-server build (GPU build is the default)
#   ./scripts/setup.sh --skip-model    # everything but the model
#   ./scripts/setup.sh --force         # re-download what is already present
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
scripts="$root/scripts"
desktop=0
cpu=0
skip_model=0
skip_llama=0
skip_wasm_opt=0
skip_tools=0
force=0

while [ $# -gt 0 ]; do
    case "$1" in
        --desktop) desktop=1 ;;
        --cpu) cpu=1 ;;
        --skip-model) skip_model=1 ;;
        --skip-llama) skip_llama=1 ;;
        --skip-wasm-opt) skip_wasm_opt=1 ;;
        --skip-tools) skip_tools=1 ;;
        --force) force=1 ;;
        -h|--help) sed -n '2,19p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

step() {
    echo
    echo "==> $1"
}

# A tool is "present" when it is on PATH. cargo is the one hard requirement:
# without it nothing else can be installed, so the script stops here rather than
# failing in the middle of a long download.
step "Checking prerequisites"
if ! command -v cargo >/dev/null 2>&1; then
    echo "cargo (Rust) was not found. Install it from https://rustup.rs, then re-run." >&2
    echo "The wasm target is also required: rustup target add wasm32-unknown-unknown" >&2
    exit 1
fi
echo "cargo: $(command -v cargo)"

if ! command -v rustup >/dev/null 2>&1; then
    echo "rustup not found; cannot ensure the wasm32 target. Install rustup if the UI build fails." >&2
else
    if rustup target list --installed 2>/dev/null | grep -q '^wasm32-unknown-unknown$'; then
        echo "wasm32-unknown-unknown target already installed."
    else
        echo "Adding the wasm32-unknown-unknown target (the UI compiles to it)."
        rustup target add wasm32-unknown-unknown
    fi
fi

if [ "$skip_tools" = 0 ]; then
    step "Installing trunk"
    if command -v trunk >/dev/null 2>&1; then
        echo "trunk already present: $(command -v trunk)"
    else
        echo "Installing trunk (cargo install trunk --locked). This compiles it; it takes a while."
        cargo install trunk --locked
    fi

    if [ "$desktop" = 1 ]; then
        step "Installing cargo-tauri"
        if command -v cargo-tauri >/dev/null 2>&1; then
            echo "cargo-tauri already present: $(command -v cargo-tauri)"
        else
            echo "Installing cargo-tauri (cargo install tauri-cli --version '^2' --locked)."
            cargo install tauri-cli --version "^2" --locked
        fi
    fi
else
    step "Skipping Rust tool install (--skip-tools)"
fi

if [ "$skip_wasm_opt" = 0 ]; then
    step "Fetching wasm-opt for trunk"
    wasm_args=()
    [ "$force" = 1 ] && wasm_args+=(--force)
    "$scripts/fetch-wasm-opt.sh" ${wasm_args[@]+"${wasm_args[@]}"}
else
    step "Skipping wasm-opt (--skip-wasm-opt)"
fi

if [ "$skip_llama" = 0 ]; then
    step "Fetching llama-server"
    llama_args=()
    [ "$cpu" = 1 ] && llama_args+=(--cpu)
    "$scripts/fetch-llama-server.sh" ${llama_args[@]+"${llama_args[@]}"}
else
    step "Skipping llama-server (--skip-llama)"
fi

if [ "$skip_model" = 0 ]; then
    step "Fetching the model"
    model_args=()
    [ "$force" = 1 ] && model_args+=(--force)
    "$scripts/fetch-model.sh" ${model_args[@]+"${model_args[@]}"}
else
    step "Skipping the model (--skip-model)"
fi

echo
echo "Setup complete. Start the app with:"
echo "  ./launch.sh                 # desktop window (or ./launch.sh browser)"
echo "  ./scripts/dev.sh            # browser tab"
echo "  ./scripts/dev.sh --desktop  # desktop window"
echo "  ./scripts/dev.sh --mock     # no model, canned answers"
