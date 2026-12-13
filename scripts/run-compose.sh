#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

manual="${MAINTIDOC_MANUAL_PATH:-doc.pdf}"
if [[ ! -f "$manual" || ! -r "$manual" ]]; then
    printf 'Manuel PDF introuvable ou illisible (%s).\n' "$manual" >&2
    exit 1
fi

export MAINTIDOC_MANUAL_PATH
MAINTIDOC_MANUAL_PATH="$(realpath -- "$manual")"
export MAINTIDOC_UID="$(id -u)"
export MAINTIDOC_GID="$(id -g)"
mkdir -p -m 700 -- backend/auth-data backend/maintenance-data backend/uploads backend/ocr-cache

exec docker compose up --build --wait "$@"
