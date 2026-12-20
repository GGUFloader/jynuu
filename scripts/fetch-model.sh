#!/usr/bin/env bash
# Downloads a model this build supports.
#
# The app can fetch any of them from its own model menu; this is the script for
# a machine that wants the weights on disk before the app ever starts.
#
# A model can be more than one file: the 35B Qwen is published split in two
# shards, and llama.cpp opens the first one and looks for the rest. Each file
# is written as `.part` and moved into place only when curl finished, because
# the app's load gate reads a file's *name* - a truncated `.gguf` would look
# like a model that is ready to run.
#
# Usage:
#   ./scripts/fetch-model.sh                    # Qwen4 35B A3B, both shards
#   ./scripts/fetch-model.sh qwen4-35b-a3b ~/models
#   ./scripts/fetch-model.sh --force            # download again over a present file
set -euo pipefail

arg="qwen4-35b-a3b"
dest="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/models"
force=0
positional=0

while [ $# -gt 0 ]; do
    case "$1" in
        --force) force=1 ;;
        --dest) dest="$2"; shift ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        -*)
            echo "unknown option: $1" >&2
            exit 2
            ;;
        *)
            positional=$((positional + 1))
            if [ "$positional" = 1 ]; then
                arg="$1"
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

qwen_repo="https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_M"

# One "url filename" pair per line: every file of the model, first shard first.
case "$arg" in
    qwen4-35b-a3b)
        files="$qwen_repo/Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_M-00001-of-00002.gguf
$qwen_repo/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
        ;;
    *)
        echo "unknown model: $arg (qwen4-35b-a3b)" >&2
        exit 2
        ;;
esac

mkdir -p "$dest"

while read -r url file; do
    [ -n "$url" ] || continue
    target="$dest/$file"
    if [ -f "$target" ] && [ "$force" = 0 ]; then
        echo "$file already present ($(du -h "$target" | cut -f1)). Pass --force to download again."
        continue
    fi
    echo "Downloading $file"
    echo "  from $url"
    echo "  to   $target"
    # The `.part` name is what keeps a half-written shard from looking like a
    # model: the gate refuses it, and the next run resumes the same part.
    curl -L -C - --fail --retry 3 --retry-delay 5 -o "$target.part" "$url"
    mv "$target.part" "$target"
done <<< "$files"

echo
echo "Done. The app scans ./models at startup, so no path needs to be set."
