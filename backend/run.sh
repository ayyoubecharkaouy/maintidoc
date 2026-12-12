#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python=.venv/bin/python
if [[ ! -x "$python" || ! -x .venv/bin/pip ]]; then
    python3 -m venv .venv
fi

"$python" -m pip install --disable-pip-version-check --quiet -r requirements.txt
exec "$python" -m uvicorn main:app --host 127.0.0.1 --port 8000 "$@"
