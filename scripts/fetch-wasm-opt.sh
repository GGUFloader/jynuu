#!/usr/bin/env bash
# Downloads the `wasm-opt` that trunk wants, into trunk's own tool cache.
#
# trunk downloads wasm-opt itself on the first release build, but it caps that
# download at 30 seconds. Binaryen's archive is over 100 MB, so on a link
# slower than a few MB/s the build dies with "operation timed out" and leaves
# the previous ui/dist in place. This script fills trunk's cache first, with a
# resumable download and no timeout; trunk then finds the binary and never asks.
#
# Usage:
#   ./scripts/fetch-wasm-opt.sh
#   ./scripts/fetch-wasm-opt.sh --version version_131
#   ./scripts/fetch-wasm-opt.sh --dest /tmp/wasm-opt-version_131 --force
set -euo pipefail

version="version_131"
dest=""
force=0

while [ $# -gt 0 ]; do
    case "$1" in
        --version) version="$2"; shift ;;
        --dest) dest="$2"; shift ;;
        --force) force=1 ;;
        -h|--help) sed -n '2,13p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

# trunk's cache directory is directories::ProjectDirs("dev", "trunkrs", "trunk")
# .cache_dir(): $XDG_CACHE_HOME/trunk (or ~/.cache/trunk) on Linux,
# ~/Library/Caches/dev.trunkrs.trunk on macOS. It looks for
# <cache>/wasm-opt-<version>/bin/wasm-opt and only downloads when it is missing.
if [ -z "$dest" ]; then
    case "$(uname -s)" in
        Darwin) dest="$HOME/Library/Caches/dev.trunkrs.trunk/wasm-opt-$version" ;;
        *) dest="${XDG_CACHE_HOME:-$HOME/.cache}/trunk/wasm-opt-$version" ;;
    esac
fi

exe="$dest/bin/wasm-opt"

if [ -x "$exe" ] && [ "$force" = 0 ]; then
    existing="$("$exe" --version 2>&1 || true)"
    if [ -n "$existing" ]; then
        echo "wasm-opt already present: $exe ($existing). Pass --force to replace it."
        exit 0
    fi
    echo "$exe does not run; fetching it again." >&2
fi

case "$(uname -s)-$(uname -m)" in
    Linux-x86_64|Linux-amd64) platform="x86_64-linux" ;;
    Linux-aarch64|Linux-arm64) platform="aarch64-linux" ;;
    Darwin-arm64) platform="arm64-macos" ;;
    Darwin-x86_64) platform="x86_64-macos" ;;
    *)
        echo "no binaryen build for $(uname -s) $(uname -m); pass --dest to point at one" >&2
        exit 2
        ;;
esac

url="https://github.com/WebAssembly/binaryen/releases/download/$version/binaryen-$version-$platform.tar.gz"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
archive="$tmp/binaryen.tar.gz"

echo "Downloading wasm-opt $version"
echo "  from $url"
echo "  to   $exe"
echo
echo "About 100 MB. This resumes if the connection drops; it has no timeout,"
echo "unlike trunk's own downloader."
echo

curl -L -C - --fail --retry 5 --retry-delay 5 -o "$archive" "$url"

stage="$tmp/stage"
mkdir -p "$stage"
echo "Extracting wasm-opt"
tar -xzf "$archive" -C "$stage"
found="$(find "$stage" -name wasm-opt -type f | head -1 || true)"
if [ -z "$found" ]; then
    echo "wasm-opt was not inside binaryen-$version-$platform.tar.gz." >&2
    exit 1
fi

mkdir -p "$(dirname "$exe")"
cp "$found" "$exe"
chmod +x "$exe"

# Say the version out loud: trunk accepts whatever sits at that path, so a
# truncated or wrong-architecture copy would only fail later, inside cargo's
# build, where it is far harder to read.
check="$("$exe" --version 2>&1 || true)"
if [ -z "$check" ]; then
    echo "$exe does not run; the archive was probably wrong for this machine." >&2
    exit 1
fi

echo
echo "Done: $exe ($check)"
echo "trunk now finds it and stops trying to download its own copy."
