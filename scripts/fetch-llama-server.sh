#!/usr/bin/env bash
# Downloads a stock `llama-server` build that can load the catalogue model.
#
# The model this build ships needs a recent llama.cpp, because its
# architecture and quant types are new. An older stock build loads the file
# without a warning and produces garbage, so this script refuses it.
#
# Linux and macOS builds ship as tarballs holding `llama-server` beside the
# shared libraries it loads through its $ORIGIN runpath, so the folder has to
# stay together in ./bin. On Linux the default is the Vulkan build when the
# machine has a Vulkan loader and an ICD, otherwise the plain CPU build;
# --cpu and --cuda override that choice.
#
# Usage:
#   ./scripts/fetch-llama-server.sh                     # latest, Vulkan if present
#   ./scripts/fetch-llama-server.sh b13523              # a specific tag
#   ./scripts/fetch-llama-server.sh b13523 ~/llama-bin  # a specific destination
#   ./scripts/fetch-llama-server.sh --cpu               # CPU-only build
#   ./scripts/fetch-llama-server.sh --cuda              # CUDA build + cudart
#   ./scripts/fetch-llama-server.sh --vulkan            # Vulkan build (AMD/Intel/NVIDIA)
#   ./scripts/fetch-llama-server.sh --rocm              # ROCm/HIP build (AMD)
#   ./scripts/fetch-llama-server.sh --asset NAME        # an exact asset name
set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
version="latest"
dest="$root/bin"
cpu=0
cuda=0
vulkan=0
rocm=0
asset=""
positional=0

while [ $# -gt 0 ]; do
    case "$1" in
        --cpu) cpu=1 ;;
        --cuda) cuda=1 ;;
        --vulkan) vulkan=1 ;;
        --rocm) rocm=1 ;;
        --dest) dest="$2"; shift ;;
        --version) version="$2"; shift ;;
        --asset) asset="$2"; shift ;;
        -h|--help) sed -n '2,22p' "$0"; exit 0 ;;
        -*)
            echo "unknown option: $1" >&2
            exit 2
            ;;
        *)
            positional=$((positional + 1))
            if [ "$positional" = 1 ]; then
                version="$1"
            elif [ "$positional" = 2 ]; then
                dest="$1"
            else
                echo "unexpected argument: $1" >&2
                exit 2
            fi
            ;;
    esac
    shift
done

if [ $((cpu + cuda + vulkan + rocm)) -gt 1 ]; then
    echo "pick one backend: --cpu, --cuda, --vulkan or --rocm" >&2
    exit 2
fi

minimum=12000
os="$(uname -s)"
machine="$(uname -m)"
case "$os" in
    Linux)
        case "$machine" in
            x86_64|amd64) arch="x64" ;;
            aarch64|arm64) arch="arm64" ;;
            *) echo "unsupported CPU architecture: $machine" >&2; exit 2 ;;
        esac
        ;;
    Darwin)
        arch="arm64"
        ;;
    *)
        echo "unsupported OS: $os. Use scripts/fetch-llama-server.ps1 on Windows." >&2
        exit 2
        ;;
esac

fetch() { curl -fsSL -H "User-Agent: jynuu" "$1"; }

# The asset names come from the release's expanded-assets fragment rather than
# the REST API: the API allows 60 anonymous calls an hour per address, and a
# shared connection exhausts that in a handful of runs. The fragment is the
# same list the release page draws.
assets_for() {
    local tag="$1"
    fetch "https://github.com/ggml-org/llama.cpp/releases/expanded_assets/$tag" \
        | grep -o "href=\"/ggml-org/llama.cpp/releases/download/$tag/[^\"]*\"" \
        | sed 's#.*/##; s/"$//' || true
}

# The newest build tag that publishes binaries. GitHub's `/releases/latest`
# points at the project's own version release (v1.2.0) now, which carries no
# binaries; the build tags (bNNNNN) are read from the public release feed.
latest_build_tag() {
    local tags tag
    tags="$(fetch "https://github.com/ggml-org/llama.cpp/releases.atom" \
        | grep -o 'releases/tag/b[0-9]*' | sed 's#.*/##' | awk '!seen[$0]++' | head -12)" || true
    for tag in $tags; do
        if [ "$(printf '%s' "$tag" | sed 's/^b//')" -ge "$minimum" ] && [ -n "$(assets_for "$tag")" ]; then
            printf '%s' "$tag"
            return 0
        fi
    done
    return 1
}

# Whether this machine can run the Vulkan build: an ICD to talk to and the
# loader to reach it. Without both the binary starts and then fails to
# enumerate a device, which reads as a broken model rather than a missing
# runtime.
has_vulkan() {
    [ "$os" = "Linux" ] || return 1
    local icd=/usr/share/vulkan/icd.d
    if [ -d "$icd" ]; then
        ls "$icd"/*.json >/dev/null 2>&1 || command -v vulkaninfo >/dev/null 2>&1 || return 1
    else
        command -v vulkaninfo >/dev/null 2>&1 || return 1
    fi
    if command -v ldconfig >/dev/null 2>&1; then
        ldconfig -p 2>/dev/null | grep -q 'libvulkan\.so\.1' || return 1
    fi
    return 0
}

if [ "$version" = "latest" ]; then
    tag="$(latest_build_tag || true)"
    if [ -z "${tag:-}" ]; then
        echo "could not find a llama.cpp build newer than b$minimum." >&2
        exit 1
    fi
else
    tag="$version"
fi
echo "Release: $tag"

build="$(printf '%s' "$tag" | grep -o 'b[0-9]*' | head -1 | tr -d b || true)"
if [ -n "${build:-}" ] && [ "$build" -lt "$minimum" ]; then
    echo "$tag is older than b$minimum, the first build this app accepts." >&2
    exit 1
fi

names="$(assets_for "$tag")"
if [ -z "$names" ]; then
    echo "no release assets found for $tag" >&2
    exit 1
fi

first_match() { printf '%s\n' "$names" | grep -E "$1" | head -1 || true; }

chosen=""
extra=""
if [ -n "$asset" ]; then
    chosen="$(printf '%s\n' "$names" | grep -Fx -- "$asset" | head -1 || true)"
    if [ -z "$chosen" ]; then
        echo "asset $asset is not in $tag. Available:" >&2
        printf '  %s\n' $names >&2
        exit 1
    fi
elif [ "$os" = "Darwin" ]; then
    chosen="$(first_match '^llama-.*-bin-macos-.*\.tar\.gz$')"
    [ -z "$chosen" ] && chosen="$(first_match '^llama-.*-bin-macos-.*\.zip$')"
else
    # Linux. Current releases ship .tar.gz; older tags shipped .zip.
    if [ "$cpu" = 1 ]; then
        chosen="$(first_match "^llama-.*-bin-ubuntu-${arch}\.tar\.gz$")"
        [ -z "$chosen" ] && chosen="$(first_match "^llama-.*-bin-ubuntu-${arch}\.zip$")"
    elif [ "$cuda" = 1 ]; then
        # The CUDA build dynamically links libcudart, which ships separately
        # as the matching cudart package. Pick the newest CUDA flavour the tag
        # publishes for this architecture.
        chosen="$(printf '%s\n' "$names" \
            | grep -E "^llama-.*-bin-ubuntu-cuda-[0-9.]+-${arch}\.tar\.gz$" \
            | sort -V | tail -1 || true)"
        if [ -n "$chosen" ]; then
            cuda_version="$(printf '%s' "$chosen" | sed -E 's/.*-cuda-([0-9.]+)-.*/\1/')"
            extra="$(first_match "^cudart-llama-${tag}-bin-ubuntu-cuda-${cuda_version}-${arch}\.tar\.gz$")"
            if [ -z "$extra" ]; then
                echo "note: $tag has a CUDA build but no cudart package for CUDA $cuda_version; the build needs libcudart installed on the system." >&2
            fi
        else
            echo "note: $tag has no CUDA build for $arch; falling back." >&2
        fi
    elif [ "$vulkan" = 1 ]; then
        chosen="$(first_match "^llama-.*-bin-ubuntu-vulkan-${arch}\.tar\.gz$")"
    elif [ "$rocm" = 1 ]; then
        chosen="$(printf '%s\n' "$names" \
            | grep -E "^llama-.*-bin-ubuntu-rocm-[0-9.]+-${arch}\.tar\.gz$" \
            | sort -V | tail -1 || true)"
        if [ -z "$chosen" ]; then
            echo "note: $tag has no ROCm build for $arch." >&2
        fi
    elif has_vulkan; then
        chosen="$(first_match "^llama-.*-bin-ubuntu-vulkan-${arch}\.tar\.gz$")"
    fi
    # No Vulkan, or no matching asset: the plain ubuntu build is CPU-only and
    # is the one asset every tag publishes.
    if [ -z "$chosen" ]; then
        chosen="$(first_match "^llama-.*-bin-ubuntu-${arch}\.tar\.gz$")"
        [ -z "$chosen" ] && chosen="$(first_match "^llama-.*-bin-ubuntu-${arch}\.zip$")"
    fi
fi

if [ -z "$chosen" ]; then
    echo "no build for $os $arch in $tag. Available:" >&2
    printf '  %s\n' $names >&2
    exit 1
fi
echo "Asset:   $chosen"
[ -n "$extra" ] && echo "Runtime: $extra"

mkdir -p "$dest"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT

download() {
    local url="$1" out="$2"
    echo "Downloading $(basename "$url")"
    echo "  from $url"
    curl -fL --retry 3 --retry-delay 5 -o "$out" "$url"
}

# Extract into a staging folder, then lift the folder that holds the binaries
# into the destination. Archives nest everything one folder deep
# (`llama-b13523/`) or under `build/bin`; the cudart package nests its own
# folder and has no `llama-server`, so its libraries are the anchor.
extract_archive() {
    local archive="$1" target="$2" stage dir anchor lib
    stage="$(mktemp -d "$tmp/stage.XXXXXX")"
    case "$archive" in
        *.tar.gz|*.tgz) tar -xzf "$archive" -C "$stage" ;;
        *.zip) unzip -q -o "$archive" -d "$stage" ;;
        *)
            echo "unknown archive type: $archive" >&2
            return 1
            ;;
    esac
    dir="$stage"
    anchor="$(find "$stage" -name llama-server -type f | head -1 || true)"
    if [ -n "$anchor" ]; then
        dir="$(dirname "$anchor")"
    else
        lib="$(find "$stage" -name 'libcudart*.so*' | head -1 || true)"
        if [ -n "$lib" ]; then
            dir="$(dirname "$lib")"
        fi
    fi
    if [ "$dir" != "$stage" ]; then
        echo "Lifting $dir into $target"
    fi
    # dotglob picks up hidden files; nullglob keeps an empty folder from
    # passing the literal `*` to mv; mv keeps symlinks and executable bits.
    (
        shopt -s dotglob nullglob
        for entry in "$dir"/*; do
            mv -f "$entry" "$target"/
        done
    )
}

main_archive="$tmp/$chosen"
download "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$chosen" "$main_archive"
echo "Extracting to $dest"
extract_archive "$main_archive" "$dest"

if [ -n "$extra" ]; then
    extra_archive="$tmp/$extra"
    download "https://github.com/ggml-org/llama.cpp/releases/download/$tag/$extra" "$extra_archive"
    extract_archive "$extra_archive" "$dest"
fi

printf '%s' "$tag" > "$dest/llama-build.txt"

if [ ! -f "$dest/llama-server" ]; then
    echo "llama-server was not found after extracting $chosen. On macOS, check quarantine with xattr." >&2
    exit 1
fi
chmod +x "$dest/llama-server" 2>/dev/null || true
if [ ! -x "$dest/llama-server" ]; then
    echo "$dest/llama-server is not executable; is the folder mounted noexec?" >&2
    exit 1
fi

echo
echo "Done: $dest/llama-server ($tag, $chosen)"
if [ "$os" = "Linux" ] && [ "$cpu" = 0 ] && [ "$cuda" = 0 ]; then
    if printf '%s' "$chosen" | grep -q vulkan; then
        echo "GPU runtime: Vulkan (llama.cpp offloads layers through the Vulkan driver)."
    elif printf '%s' "$chosen" | grep -q rocm; then
        echo "GPU runtime: ROCm/HIP (AMD)."
    else
        echo "CPU runtime: no Vulkan loader/ICD found, so this is the CPU-only build."
        echo "For GPU offload fetch the Vulkan build on a machine with Vulkan, or run --cuda / --rocm."
    fi
fi
echo "The app also looks in ./bin and on PATH."
