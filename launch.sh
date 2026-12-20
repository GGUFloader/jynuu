#!/usr/bin/env bash
# Jynuu: one command from a checkout to the running app on Linux.
#
#   ./launch.sh                the Jynuu desktop window
#   ./launch.sh browser        the UI in the default browser instead
#   ./launch.sh mock           canned answers, no model or llama-server needed
#   ./launch.sh cpu            CPU and RAM only: no GPU, no VRAM
#   ./launch.sh port 8742      browser port (the desktop window picks its own)
#   ./launch.sh noopen         with browser, start without opening a page
#
# `cpu` is a mode, not just a download choice: it fetches a CPU-only
# llama-server into ./bin-cpu (the runtime in ./bin is left alone) and starts
# the app with JYNUU_CPU_ONLY=1, so no layer, KV cache or host operation
# reaches a device. Combine it freely: ./launch.sh cpu browser.
#
# The first run fills the gaps: the wasm target, trunk and a stock llama-server
# (Vulkan when the machine has a Vulkan driver, CPU otherwise). The model is
# not the launcher's business: the app starts without one and the model menu
# downloads it (or picks an existing folder). The app itself is still
# scripts/dev.sh; this file adds the checks a first run needs. Windows has
# launch.bat for the same job.
set -uo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$root"

port="${JYNUU_PORT:-8731}"
mock=0
browser=0
cpu=0
noopen=0

while [ $# -gt 0 ]; do
    arg="$1"
    arg="${arg#--}"
    case "$arg" in
        mock) mock=1 ;;
        browser|web) browser=1 ;;
        desktop) browser=0 ;;
        cpu) cpu=1 ;;
        noopen) noopen=1 ;;
        port)
            if [ $# -ge 2 ]; then
                port="$2"
                shift
            fi
            ;;
        -h|help)
            sed -n '2,20p' "$0"
            exit 0
            ;;
        *)
            echo "unknown option: $1" >&2
            exit 2
            ;;
    esac
    shift
done

app_running() {
    command -v curl >/dev/null 2>&1 || return 1
    curl -fsS --max-time 2 "http://127.0.0.1:$port/api/health" 2>/dev/null \
        | grep -q '"ok"[[:space:]]*:[[:space:]]*true'
}

desktop_running() {
    command -v pgrep >/dev/null 2>&1 || return 1
    pgrep -x jynuu-desktop >/dev/null 2>&1
}

open_browser() {
    if command -v xdg-open >/dev/null 2>&1; then
        xdg-open "http://127.0.0.1:$port" >/dev/null 2>&1 &
    fi
}

if [ "$browser" = 0 ]; then
    if desktop_running; then
        echo "Jynuu is already open. Close its window before starting another copy."
        exit 0
    fi
else
    if app_running; then
        echo "Jynuu is already running on port $port."
        if [ "$noopen" = 0 ]; then open_browser; fi
        exit 0
    fi
fi

if ! command -v cargo >/dev/null 2>&1; then
    echo "Rust is not installed. Get it from https://rustup.rs and run this file again."
    exit 1
fi
if ! command -v rustup >/dev/null 2>&1; then
    echo "rustup was not found. Install Rust from https://rustup.rs and run this file again."
    exit 1
fi

# The desktop window is a Tauri app, and on Linux Tauri links the system
# WebKitGTK and GTK libraries at build time. Check them before spending
# minutes on trunk and the runtime download, and say exactly what to install.
if [ "$browser" = 0 ]; then
    missing=()
    if ! command -v pkg-config >/dev/null 2>&1; then
        missing+=("pkg-config")
    else
        pkg-config --exists webkit2gtk-4.1 || missing+=("webkit2gtk-4.1")
        pkg-config --exists gtk+-3.0 || missing+=("gtk+-3.0")
    fi
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "The desktop window needs the Tauri Linux system libraries: ${missing[*]}"
        echo "  Debian/Ubuntu: sudo apt-get install -y libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev"
        echo "  Fedora:        sudo dnf install -y webkit2gtk4.1-devel openssl-devel curl wget file libappindicator-gtk3-devel librsvg2-devel"
        echo "  Arch:          sudo pacman -S --needed webkit2gtk-4.1 base-devel curl wget file openssl appmenu-gtk-module libappindicator-gtk3 librsvg"
        echo "Or run the browser version instead: ./launch.sh browser"
        exit 1
    fi
fi

if ! rustup target list --installed 2>/dev/null | grep -q '^wasm32-unknown-unknown$'; then
    echo "Adding the wasm32 build target..."
    rustup target add wasm32-unknown-unknown || {
        echo "Jynuu could not start: rustup target add failed."
        exit 1
    }
fi

if ! command -v trunk >/dev/null 2>&1; then
    echo "trunk is not installed. Installing it now; this takes a few minutes."
    cargo install trunk --locked || {
        echo "Jynuu could not start: cargo install trunk failed."
        exit 1
    }
fi

ensure_runtime() {
    if [ -n "${JYNUU_LLAMA_SERVER:-}" ] && [ -x "${JYNUU_LLAMA_SERVER}" ]; then
        return 0
    fi
    if [ -x "bin/llama-server" ]; then
        return 0
    fi
    if command -v llama-server >/dev/null 2>&1; then
        return 0
    fi
    echo
    echo "llama-server was not found. Fetching a stock build into ./bin ..."
    if ! ./scripts/fetch-llama-server.sh; then
        echo
        echo "Could not fetch llama-server. Check the network and try again,"
        echo "or run this launcher with: ./launch.sh mock"
        return 1
    fi
    return 0
}

if [ "$mock" = 0 ] && [ "$cpu" = 0 ]; then
    ensure_runtime || exit 1
fi

args=(--port "$port")
[ "$mock" = 1 ] && args+=(--mock)

if [ "$cpu" = 1 ]; then
    launcher="./scripts/cpu-only.sh"
else
    launcher="./scripts/dev.sh"
fi

if [ "$browser" = 0 ]; then
    echo
    if [ "$cpu" = 1 ]; then
        echo "Starting the Jynuu desktop window on CPU and RAM only."
    else
        echo "Starting the Jynuu desktop window..."
    fi
    echo "The first build can take a few minutes. Leave this window open; closing the app window stops it."
    echo
    "$launcher" --desktop "${args[@]}"
    status=$?
    if [ "$status" -ne 0 ]; then
        echo
        echo "Jynuu could not start."
        exit 1
    fi
    exit 0
fi

echo
if [ "$cpu" = 1 ]; then
    echo "Starting Jynuu on http://127.0.0.1:$port using CPU and RAM only."
else
    echo "Starting Jynuu on http://127.0.0.1:$port"
fi
echo "The first build can take a few minutes. Leave this window open; Ctrl+C stops the app."
echo
open_pid=""
if [ "$noopen" = 0 ]; then
    ./scripts/open-ui.sh "$port" &
    open_pid=$!
fi
"$launcher" "${args[@]}"
status=$?
if [ -n "$open_pid" ]; then
    kill "$open_pid" 2>/dev/null || true
fi
echo
echo "Jynuu stopped."
exit "$status"
