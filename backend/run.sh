#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python=.venv/bin/python
if [[ ! -x "$python" || ! -x .venv/bin/pip ]]; then
    python3 -m venv .venv
fi

"$python" -m pip install --disable-pip-version-check --quiet -r requirements.txt

if ! npm ls --depth=0 --silent >/dev/null 2>&1; then
    npm ci --no-audit --no-fund
fi

exec "$python" -m uvicorn main:app --host 127.0.0.1 --port 8000 --no-access-log "$@"
