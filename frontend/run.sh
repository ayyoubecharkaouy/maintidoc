#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! npm ls --depth=0 --silent >/dev/null 2>&1; then
    npm ci --no-audit --no-fund
fi

backend_is_running() {
    ( : >/dev/tcp/127.0.0.1/8000 ) 2>/dev/null
}

if [[ -n "${BACKEND_URL:-}" ]] || backend_is_running; then
    exec npm run dev -- "$@"
fi

../backend/run.sh &
backend_pid=$!
trap '
    kill "$backend_pid" 2>/dev/null || true
    wait "$backend_pid" 2>/dev/null || true
' EXIT

while ! backend_is_running; do
    if ! kill -0 "$backend_pid" 2>/dev/null; then
        wait "$backend_pid"
        printf '%s\n' 'FastAPI s’est arrêté avant le démarrage du site.' >&2
        exit 1
    fi
    sleep 0.2
done

npm run dev -- "$@"
