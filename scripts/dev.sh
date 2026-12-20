#!/usr/bin/env bash
# Builds the UI and starts the backend, which serves that UI.
#
#   ./scripts/dev.sh              # release UI, then serve in the browser
#   ./scripts/dev.sh --desktop    # build and run the Tauri window (no Tauri CLI)
#   ./scripts/dev.sh --watch      # trunk serve on :5174, backend on :8731
#   ./scripts/dev.sh --mock       # no model, canned answers
#   ./scripts/dev.sh --port 8742  # another port
#
# In --watch mode, trunk serves the UI on :5174 for styles and markup work and
# the backend runs on :8731. The UI talks to the origin that served it, so to
# exercise the app end to end build the UI and open the server's own port.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${JYNUU_PORT:-8731}"
watch=0
mock=0
desktop=0

while [ $# -gt 0 ]; do
    case "$1" in
        --watch) watch=1 ;;
        --mock) mock=1 ;;
        --desktop) desktop=1 ;;
        --port) port="$2"; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

export JYNUU_PORT="$port"
[ "$mock" = 1 ] && export JYNUU_MOCK_MODEL=1

# Tauri on Linux links the system WebKitGTK and GTK libraries at build time.
# Say what is missing instead of letting pkg-config fail inside a build script.
ensure_tauri_deps() {
    local missing=()
    if ! command -v pkg-config >/dev/null 2>&1; then
        missing+=("pkg-config")
    else
        pkg-config --exists webkit2gtk-4.1 || missing+=("webkit2gtk-4.1")
        pkg-config --exists gtk+-3.0 || missing+=("gtk+-3.0")
    fi
    if [ "${#missing[@]}" -gt 0 ]; then
        echo "The desktop window needs the Tauri Linux system libraries: ${missing[*]}" >&2
        echo "  Debian/Ubuntu: sudo apt-get install -y libwebkit2gtk-4.1-dev build-essential curl wget file libxdo-dev libssl-dev libayatana-appindicator3-dev librsvg2-dev" >&2
        echo "  Fedora:        sudo dnf install -y webkit2gtk4.1-devel openssl-devel curl wget file libappindicator-gtk3-devel librsvg2-devel" >&2
        echo "  Arch:          sudo pacman -S --needed webkit2gtk-4.1 base-devel curl wget file openssl appmenu-gtk-module libappindicator-gtk3 librsvg" >&2
        echo "Or use the browser version: ./scripts/dev.sh" >&2
        exit 1
    fi
}

# trunk fetches wasm-opt itself on the first release build, under a hard 30 s
# timeout; binaryen's archive is over 100 MB, so on a slow link that download
# times out and the build stops with the old ui/dist still in place.
# fetch-wasm-opt.sh seeds trunk's cache first and is a no-op when the binary is
# already there, so calling it on every build is cheap. A failure is not fatal:
# trunk still gets its own chance to download it.
ensure_wasm_opt() {
    if [ -x "$root/scripts/fetch-wasm-opt.sh" ]; then
        "$root/scripts/fetch-wasm-opt.sh" || true
    fi
}

if [ "$desktop" = 0 ] && ! command -v trunk >/dev/null 2>&1; then
    echo "trunk is not installed. Install it with: cargo install trunk --locked" >&2
    echo "Without trunk the backend still runs, but it has no UI to serve." >&2
fi

if [ "$desktop" = 1 ]; then
    ensure_tauri_deps
    if ! command -v trunk >/dev/null 2>&1; then
        echo "--desktop needs trunk to build the UI first: cargo install trunk --locked" >&2
        exit 1
    fi
    ensure_wasm_opt
    ( cd "$root/ui" && trunk build --release )
    # trunk leaves an empty `.trunk-lock` in dist. Tauri embeds every file it
    # finds under frontendDist, and the lock file fails to read on some
    # platforms with an error that names the asset's hash rather than the file.
    rm -f "$root/ui/dist/.trunk-lock"
    ( cd "$root" && cargo build -p jynuu-desktop )
    cd "$root"
    exec "$root/target/debug/jynuu-desktop"
fi

if [ "$watch" = 1 ] && command -v trunk >/dev/null 2>&1; then
    # Backend in the background, UI dev server in front. Do not `exec` trunk:
    # replacing the shell would skip the EXIT trap and leave the backend
    # running after Ctrl+C.
    ( cd "$root" && cargo run -p jynuu-api ) &
    backend=$!
    trap 'kill "$backend" 2>/dev/null || true' EXIT INT TERM
    cd "$root/ui"
    trunk serve
    exit 0
fi

if command -v trunk >/dev/null 2>&1; then
    ensure_wasm_opt
    ( cd "$root/ui" && trunk build --release )
fi

cd "$root"
exec cargo run -p jynuu-api
