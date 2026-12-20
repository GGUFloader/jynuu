#!/usr/bin/env bash
# Builds the two Jynuu desktop variants on Linux as portable folders:
#
#   CPU   jynuu-desktop built with --features cpu-only, ui/dist, bin-cpu
#         (the complete CPU llama-server runtime). The CPU-only mode is
#         compiled in.
#
#   CUDA  jynuu-desktop built with --features gpu-cuda, for NVIDIA cards:
#         ui/dist and bin-cuda (the complete CUDA llama-server runtime:
#         ggml-cuda.dll, cudart, cuBLAS, cuBLASLt).
#
# The Windows installer script (package-desktop.ps1) builds the same two
# variants as NSIS setup executables with Tauri's bundler.
#
# Usage:
#   ./scripts/package-desktop.sh                  # both into ./dist
#   ./scripts/package-desktop.sh --variant cpu    # CPU-only only
#   ./scripts/package-desktop.sh --variant cuda   # CUDA only
#   ./scripts/package-desktop.sh --skip-build     # reuse the built exe
#   ./scripts/package-desktop.sh --skip-runtime   # reuse ./bin-* runtimes
#   ./scripts/package-desktop.sh --no-zip         # leave folders only
#
# Each variant becomes dist/Jynuu-<version>-<CPU|CUDA>-<arch>/ and, unless
# --no-zip is given, a matching .zip next to it. The model is not bundled; the
# window downloads it or finds it in models/ beside the executable.
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
variant="all"
out_dir=""
version=""
skip_build=0
skip_runtime=0
no_zip=0
force=0

while [ $# -gt 0 ]; do
    case "$1" in
        --variant) variant="$2"; shift ;;
        --out) out_dir="$2"; shift ;;
        --version) version="$2"; shift ;;
        --skip-build) skip_build=1 ;;
        --skip-runtime) skip_runtime=1 ;;
        --no-zip) no_zip=1 ;;
        --force) force=1 ;;
        -h|--help) sed -n '2,28p' "$0"; exit 0 ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

case "$variant" in
    all|cpu|cuda) ;;
    *) echo "variant must be all, cpu or cuda" >&2; exit 2 ;;
esac

if [ -z "$out_dir" ]; then out_dir="$root/dist"; fi
mkdir -p "$out_dir"
out_dir="$(cd "$out_dir" && pwd)"

if [ -z "$version" ]; then
    version="$(sed -n 's/^version[[:space:]]*=[[:space:]]*"\([^"]*\)".*/\1/p' "$root/Cargo.toml" | head -1)"
fi
if [ -z "$version" ]; then echo "could not read the workspace version from Cargo.toml" >&2; exit 1; fi

case "$(uname -m)" in
    x86_64|amd64) arch="x64" ;;
    aarch64|arm64) arch="arm64" ;;
    *) echo "unsupported CPU architecture: $(uname -m)" >&2; exit 2 ;;
esac

target_dir="${CARGO_TARGET_DIR:-$root/target}"
desktop_exe="$target_dir/release/jynuu-desktop"
ui_dist="$root/ui/dist"

ensure_ui() {
    if [ "$skip_build" = 1 ]; then
        if [ ! -f "$ui_dist/index.html" ]; then
            echo "ui/dist is missing; run without --skip-build or build it with: cd ui && trunk build --release" >&2
            exit 1
        fi
        return
    fi
    if ! command -v trunk >/dev/null 2>&1; then
        echo "trunk is required to build the UI: cargo install trunk --locked" >&2
        exit 1
    fi
    if [ -x "$root/scripts/fetch-wasm-opt.sh" ]; then "$root/scripts/fetch-wasm-opt.sh" || true; fi
    ( cd "$root/ui" && trunk build --release )
    rm -f "$ui_dist/.trunk-lock"
}

build_desktop() {
    local flavor="$1"
    if [ "$skip_build" = 1 ] && [ -x "$desktop_exe" ]; then return; fi
    local args=(build -p jynuu-desktop --release)
    case "$flavor" in
        cpu) args+=(--features cpu-only) ;;
        cuda) args+=(--features gpu-cuda) ;;
    esac
    echo "Building jynuu-desktop ($flavor)..."
    ( cd "$root" && cargo "${args[@]}" )
    if [ ! -x "$desktop_exe" ]; then echo "the build did not produce $desktop_exe" >&2; exit 1; fi
}

ensure_runtime() {
    local cache="$1" backend="$2" flag="$3"
    local server="$cache/llama-server"
    if [ "$skip_runtime" = 1 ]; then
        if [ ! -x "$server" ]; then
            echo "no runtime in $cache; run without --skip-runtime or fetch it with scripts/fetch-llama-server.sh $flag --dest \"$cache\"" >&2
            exit 1
        fi
        return
    fi
    if [ "$force" = 1 ]; then
        rm -f "$server"
    fi
    if [ "$force" = 1 ] || [ ! -x "$server" ]; then
        echo "Runtime $backend -> $cache"
        "$root/scripts/fetch-llama-server.sh" "$flag" --dest "$cache"
    else
        echo "Runtime $backend already cached in $cache"
    fi
    if [ ! -x "$server" ]; then echo "no executable llama-server after fetching $backend into $cache" >&2; exit 1; fi
}

new_stage() {
    local name="$1" stage="$out_dir/$1"
    rm -rf "$stage"
    mkdir -p "$stage/ui"
    cp -R "$ui_dist" "$stage/ui/dist"
    printf '%s' "$stage"
}

write_readme() {
    local stage="$1" flavor="$2"
    case "$flavor" in
        cpu)
            cat > "$stage/README.txt" <<EOF
Jynuu $version - CPU-only desktop build ($arch)

This build runs the model on CPU and RAM only. The CPU-only mode is compiled
in: no layer, KV cache or host operation is sent to a GPU, even if one is
present. It ships with a CPU-only llama-server in bin-cpu/.

Run ./jynuu-desktop. On first launch the window looks for the model in
models/ beside the executable (Qwen4 35B A3B, two shards, about 33 GB) and
offers to download it when it is missing.
EOF
            ;;
        cuda)
            cat > "$stage/README.txt" <<EOF
Jynuu $version - CUDA desktop build ($arch) - NVIDIA GPUs

This build is for NVIDIA graphics cards. It ships the complete CUDA
llama-server runtime in bin-cuda/ (ggml-cuda.dll, cudart, cuBLAS and
cuBLASLt) and looks only at that folder.

Run ./jynuu-desktop. On first launch the window looks for the model in
models/ beside the executable (Qwen4 35B A3B, two shards, about 33 GB) and
offers to download it when it is missing.
EOF
            ;;
    esac
}

compress_stage() {
    local stage="$1" name="$2"
    if command -v zip >/dev/null 2>&1; then
        rm -f "$out_dir/$name.zip"
        echo "Zipping $name.zip ..."
        ( cd "$out_dir" && zip -qr "$name.zip" "$name" )
    else
        rm -f "$out_dir/$name.tar.gz"
        echo "Archiving $name.tar.gz ..."
        tar -czf "$out_dir/$name.tar.gz" -C "$out_dir" "$name"
    fi
}

package_cpu() {
    local name="Jynuu-$version-CPU-$arch"
    build_desktop cpu
    ensure_runtime "$root/bin-cpu" "Cpu" "--cpu"
    local stage
    stage="$(new_stage "$name")"
    cp "$desktop_exe" "$stage/jynuu-desktop"
    cp -R "$root/bin-cpu" "$stage/bin-cpu"
    write_readme "$stage" cpu
    echo "Built $stage"
    [ "$no_zip" = 1 ] || compress_stage "$stage" "$name"
}

package_cuda() {
    local name="Jynuu-$version-CUDA-$arch"
    build_desktop cuda
    ensure_runtime "$root/bin-cuda" "Cuda" "--cuda"
    local stage
    stage="$(new_stage "$name")"
    cp "$desktop_exe" "$stage/jynuu-desktop"
    cp -R "$root/bin-cuda" "$stage/bin-cuda"
    write_readme "$stage" cuda
    echo "Built $stage"
    [ "$no_zip" = 1 ] || compress_stage "$stage" "$name"
}

ensure_ui
if [ "$variant" = "all" ] || [ "$variant" = "cpu" ]; then package_cpu; fi
if [ "$variant" = "all" ] || [ "$variant" = "cuda" ]; then package_cuda; fi

echo
echo "Packaged into $out_dir"
ls -lh "$out_dir"
if [ "$no_zip" = 0 ] && command -v sha256sum >/dev/null 2>&1; then
    ( cd "$out_dir" && for f in *.zip *.tar.gz; do [ -f "$f" ] && sha256sum "$f"; done > SHA256SUMS.txt || true )
fi
