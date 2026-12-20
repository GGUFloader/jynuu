#!/usr/bin/env bash
# Convert every Office file in a folder with LibreOffice and fail if one comes
# out empty.
#
# Package validation proves a file is self-consistent, not that a viewer draws
# it: a duplicated line, a lost style or a broken table all pass validation and
# only show up when the file is opened. This is the smallest honest rendering
# signal a machine can give without Microsoft Office. It is optional on
# purpose - a machine without LibreOffice prints that it skipped and exits 0,
# because a check that cannot run must not look like a failure.
#
#   ./scripts/render-check.sh [path] [--out DIR] [--soffice PATH]
#
# Where soffice lives is not assumed. --soffice names it for one run;
# JYNUU_SOFFICE names it for every run; otherwise PATH and the usual install
# folders are checked.
set -euo pipefail

path="agent_workspace"
out_dir=""
soffice=""
positional=0

while [ $# -gt 0 ]; do
    case "$1" in
        --out) out_dir="$2"; shift ;;
        --soffice) soffice="$2"; shift ;;
        -h|--help) sed -n '2,16p' "$0"; exit 0 ;;
        -*) echo "unknown option: $1" >&2; exit 2 ;;
        *)
            positional=$((positional + 1))
            if [ "$positional" = 1 ]; then
                path="$1"
            else
                echo "unexpected argument: $1" >&2
                exit 2
            fi
            ;;
    esac
    shift
done

if [ ! -e "$path" ]; then
    echo "no folder at $path, so there is nothing to render"
    exit 0
fi

# A named path is an instruction, not a hint: if it is wrong, say so rather
# than quietly skipping a check the caller asked for.
soffice_exe=""
if [ -n "$soffice" ]; then
    if [ ! -x "$soffice" ]; then
        echo "no executable soffice at $soffice, as --soffice said" >&2
        exit 1
    fi
    soffice_exe="$soffice"
fi

if [ -z "$soffice_exe" ] && [ -n "${JYNUU_SOFFICE:-}" ]; then
    if [ -x "${JYNUU_SOFFICE}" ]; then
        soffice_exe="$JYNUU_SOFFICE"
    fi
fi

if [ -z "$soffice_exe" ] && command -v soffice >/dev/null 2>&1; then
    soffice_exe="$(command -v soffice)"
fi

if [ -z "$soffice_exe" ]; then
    for candidate in \
        /usr/bin/soffice \
        /usr/lib/libreoffice/program/soffice \
        /usr/local/bin/soffice \
        /opt/libreoffice*/program/soffice \
        /snap/bin/libreoffice; do
        if [ -x "$candidate" ]; then
            soffice_exe="$candidate"
            break
        fi
    done
fi

if [ -z "$soffice_exe" ]; then
    echo "no LibreOffice installed, so the render check is skipped"
    exit 0
fi

files=()
while IFS= read -r -d '' file; do
    files+=("$file")
done < <(find "$path" -type f \( -iname '*.docx' -o -iname '*.xlsx' -o -iname '*.pptx' \) -print0)

if [ "${#files[@]}" -eq 0 ]; then
    echo "no Office files under $path"
    exit 0
fi

if [ -z "$out_dir" ]; then
    out_dir="$(mktemp -d "${TMPDIR:-/tmp}/jynuu-render-XXXXXX")"
fi
mkdir -p "$out_dir"

failed=0
for file in "${files[@]}"; do
    "$soffice_exe" --headless --convert-to pdf --outdir "$out_dir" "$file" >/dev/null 2>&1 || true
    name="$(basename "$file")"
    pdf="$out_dir/${name%.*}.pdf"
    if [ -s "$pdf" ]; then
        echo "rendered $name"
    else
        echo "FAILED to render $name"
        failed=$((failed + 1))
    fi
done

if [ "$failed" -gt 0 ]; then
    echo "$failed of ${#files[@]} file(s) did not render"
    exit 1
fi
echo "${#files[@]} file(s) rendered to $out_dir"
