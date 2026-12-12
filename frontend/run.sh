#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if ! npm ls --depth=0 --silent >/dev/null 2>&1; then
    npm ci --no-audit --no-fund
fi

exec npm run dev -- "$@"
