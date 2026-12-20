#!/usr/bin/env bash
# Opens the app in the default browser once its health endpoint answers.
#
# launch.sh starts this in the background before the server, so a cold
# `cargo run` (which can compile for minutes) still lands on a page that is
# ready instead of a connection error. It gives up after the timeout and exits
# quietly.
#
#   ./scripts/open-ui.sh [port]
set -euo pipefail

port="${1:-${JYNUU_PORT:-8731}}"
timeout="${JYNUU_OPEN_TIMEOUT:-1800}"
url="http://127.0.0.1:$port"
deadline=$(( $(date +%s) + timeout ))

while [ "$(date +%s)" -lt "$deadline" ]; do
    if command -v curl >/dev/null 2>&1 \
        && curl -fsS --max-time 2 "$url/api/health" 2>/dev/null \
            | grep -q '"ok"[[:space:]]*:[[:space:]]*true'; then
        if command -v xdg-open >/dev/null 2>&1; then
            xdg-open "$url" >/dev/null 2>&1 || true
        elif command -v gio >/dev/null 2>&1; then
            gio open "$url" >/dev/null 2>&1 || true
        fi
        exit 0
    fi
    sleep 0.5
done
exit 1
