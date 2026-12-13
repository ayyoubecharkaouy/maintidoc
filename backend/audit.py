import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal


AUTH_DATABASE_ENV = "MAINTIDOC_AUTH_DB"
Event = Literal["login", "logout", "pdf_upload", "pdf_access_denied", "ticket_draft", "ticket_approval", "role_denied"]
logger = logging.getLogger(__name__)


def accounts_path() -> Path:
    default = Path(__file__).resolve().parent / "auth-data" / "accounts.sqlite3"
    return Path(os.environ.get(AUTH_DATABASE_ENV, default)).expanduser().resolve()


def audit_path() -> Path:
    return accounts_path().with_suffix(".audit.jsonl")


def record(event: Event, status: int, actor: str | None = None, resource: str | None = None) -> None:
    entry = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "event": event,
        "status": status,
        "actor": actor,
        "resource": resource,
    }
    data = (json.dumps(entry, ensure_ascii=True, separators=(",", ":")) + "\n").encode()
    try:
        path = audit_path()
        path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        flags = os.O_APPEND | os.O_CREAT | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        descriptor = os.open(path, flags, 0o600)
        try:
            if os.write(descriptor, data) != len(data):
                raise OSError("Écriture incomplète.")
        finally:
            os.close(descriptor)
    except OSError:
        logger.warning("Le journal d’audit est indisponible.")
