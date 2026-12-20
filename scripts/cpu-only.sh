#!/usr/bin/env bash
# Runs the whole app on CPU and RAM only: no GPU, no VRAM, no CUDA context.
#
#   ./scripts/cpu-only.sh                  # browser on :8731
#   ./scripts/cpu-only.sh --desktop        # the Tauri window instead
#   ./scripts/cpu-only.sh --threads 8      # a fixed core count
#   ./scripts/cpu-only.sh --mock           # no model at all
#   ./scripts/cpu-only.sh --watch          # trunk serve on :5174
#
# Two things make a run CPU-only, and this sets up both:
#
#   1. A CPU build of llama-server in ./bin-cpu, when one can be fetched. The
#      installed build still works under JYNUU_CPU_ONLY - `--device none`
#      stops it offloading - but a build with no GPU backend cannot reach a
#      card even if a flag is ignored. The build in ./bin is left alone.
#   2. JYNUU_CPU_ONLY=1, which the backend reads to pass -ngl 0, --device
#      none, --no-kv-offload and --no-op-offload, and to hide every
#      accelerator from the child process. Without it the engine's -ngl
#      default is `auto`, which offloads whatever llama.cpp decides fits.
#
# Everything else is scripts/dev.sh: it builds the UI and starts the backend.

set -euo pipefail

root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
port="${JYNUU_PORT:-8731}"
threads=0
mock=0
watch=0
desktop=0
fetch=1

while [ $# -gt 0 ]; do
    case "$1" in
        --mock) mock=1 ;;
        --watch) watch=1 ;;
        --desktop) desktop=1 ;;
        --no-fetch) fetch=0 ;;
        --port) port="$2"; shift ;;
        --threads) threads="$2"; shift ;;
        *) echo "unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

export JYNUU_CPU_ONLY=1
[ "$threads" -gt 0 ] && export JYNUU_THREADS="$threads"

cpu_bin="$root/bin-cpu"
cpu_server="$cpu_bin/llama-server"

# A CPU-only runtime is a preference, not a requirement: the flags alone keep
# the model in RAM, so a failed download falls back to the installed build.
if [ "$fetch" = 1 ] && [ ! -x "$cpu_server" ]; then
    echo "Fetching a CPU-only llama-server build into ./bin-cpu ..."
    "$root/scripts/fetch-llama-server.sh" --cpu --dest "$cpu_bin" || \
        echo "Could not fetch a CPU-only build; using the installed llama-server." >&2
fi

if [ -x "$cpu_server" ]; then
    export JYNUU_LLAMA_SERVER="$cpu_server"
    echo "CPU-only runtime: $cpu_server"
else
    echo "No CPU-only build in ./bin-cpu; using the installed llama-server with the CPU-only flags."
    echo "Its GPU backend is disabled for this run, but the binary still contains one."
fi

echo "CPU and RAM only: no layer, KV cache or host operation is sent to a device."

args=(--port "$port")
[ "$mock" = 1 ] && args+=(--mock)
[ "$watch" = 1 ] && args+=(--watch)
[ "$desktop" = 1 ] && args+=(--desktop)

exec "$root/scripts/dev.sh" "${args[@]}"
