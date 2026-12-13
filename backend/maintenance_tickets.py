import os
import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, StringConstraints


DATABASE_ENV = "MAINTIDOC_MAINTENANCE_DB"


class TicketDetails(BaseModel):
    title: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
    description: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


class TicketDraft(TicketDetails):
    id: UUID
    equipment_id: str


class Ticket(BaseModel):
    id: str
    title: str
    status: Literal["open", "in_progress", "closed"]
    description: str | None = None
    created_at: datetime | None = None


def database_path() -> Path:
    default = Path(__file__).resolve().parent / "maintenance-data" / "tickets.sqlite3"
    return Path(os.environ.get(DATABASE_ENV, default)).expanduser().resolve()


def connect() -> sqlite3.Connection:
    path = database_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("""
            CREATE TABLE IF NOT EXISTS ticket_drafts (
                number INTEGER PRIMARY KEY,
                id TEXT NOT NULL UNIQUE,
                equipment_id TEXT NOT NULL,
                title TEXT NOT NULL,
                description TEXT NOT NULL,
                prepared_at TEXT NOT NULL,
                approved_at TEXT,
                created_at TEXT,
                CHECK (created_at IS NULL OR approved_at IS NOT NULL)
            )
        """)
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def prepare_draft(equipment_id: str, details: TicketDetails) -> TicketDraft:
    draft = TicketDraft(id=uuid4(), equipment_id=equipment_id, **details.model_dump())
    with closing(connect()) as connection, connection:
        connection.execute(
            "INSERT INTO ticket_drafts (id, equipment_id, title, description, prepared_at) VALUES (?, ?, ?, ?, ?)",
            (str(draft.id), equipment_id, draft.title, draft.description, datetime.now(timezone.utc).isoformat()),
        )
    return draft


def approve_draft(draft_id: UUID) -> bool:
    with closing(connect()) as connection, connection:
        updated = connection.execute(
            "UPDATE ticket_drafts SET approved_at = COALESCE(approved_at, ?) WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), str(draft_id)),
        )
        return updated.rowcount == 1


def to_ticket(row: sqlite3.Row) -> Ticket:
    return Ticket(
        id=f"TIC-D-{row['number']:04d}", title=row["title"], description=row["description"],
        status="open", created_at=row["created_at"],
    )


def create_approved_ticket(draft_id: UUID) -> Ticket | None:
    with closing(connect()) as connection, connection:
        # The same approved draft always retains its ticket number and creation time.
        row = connection.execute("""
            UPDATE ticket_drafts
            SET created_at = COALESCE(created_at, ?)
            WHERE id = ? AND approved_at IS NOT NULL
            RETURNING number, title, description, created_at
        """, (datetime.now(timezone.utc).isoformat(), str(draft_id))).fetchone()
        return to_ticket(row) if row is not None else None


def created_tickets(equipment_id: str) -> list[Ticket]:
    with closing(connect()) as connection:
        rows = connection.execute("""
            SELECT number, title, description, created_at
            FROM ticket_drafts
            WHERE equipment_id = ? AND created_at IS NOT NULL
            ORDER BY created_at DESC, number DESC
        """, (equipment_id,))
        return [to_ticket(row) for row in rows]
