import logging
import sqlite3
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal
from uuid import UUID

from anyio import fail_after
from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, HTTPException, Response
from pydantic import BaseModel

if __package__:
    from .audit import record
    from .auth import Session, require_session, require_technician
    from .maintenance_mcp import DEMO_EQUIPMENT, Equipment, EquipmentHistory, EquipmentId, OpenTickets
    from .maintenance_tickets import DATABASE_ENV, Ticket, TicketDetails, TicketDraft, approve_draft, database_path, prepare_draft
else:
    from audit import record
    from auth import Session, require_session, require_technician
    from maintenance_mcp import DEMO_EQUIPMENT, Equipment, EquipmentHistory, EquipmentId, OpenTickets
    from maintenance_tickets import DATABASE_ENV, Ticket, TicketDetails, TicketDraft, approve_draft, database_path, prepare_draft


router = APIRouter(prefix="/maintenance")
logger = logging.getLogger(__name__)
TechnicianSession = Annotated[Session, Depends(require_technician)]


class EquipmentOverview(EquipmentHistory):
    equipment: Equipment
    source: Literal["demo"] = "demo"
    tickets: list[Ticket]


class TicketApproval(BaseModel):
    confirmed: Literal[True]


@asynccontextmanager
async def maintenance_client():
    try:
        from mcp import Client, MCPError, StdioServerParameters
    except ImportError as error:
        raise HTTPException(status_code=503, detail="Installe les dépendances du backend pour activer MCP.") from error

    server = StdioServerParameters(
        command=sys.executable,
        args=[str(Path(__file__).with_name("maintenance_mcp.py"))],
        env={DATABASE_ENV: str(database_path())},
    )
    try:
        with fail_after(10):
            async with Client(server) as client:
                yield client
    except (OSError, TimeoutError, MCPError, ValueError, ExceptionGroup) as error:
        logger.warning("Échec de la consultation MCP (%s)", type(error).__name__)
        raise HTTPException(status_code=502, detail="Le service de maintenance MCP est indisponible.") from error


@router.get("/equipment/{equipment_id}", dependencies=[Depends(require_session)])
async def equipment_overview(equipment_id: EquipmentId, response: Response) -> EquipmentOverview:
    response.headers["Cache-Control"] = "no-store"
    arguments = {"equipment_id": equipment_id}
    async with maintenance_client() as client:
        result = await client.call_tool("get_equipment_history", arguments)
        if result.is_error:
            raise ValueError("get_equipment_history")
        history = EquipmentHistory.model_validate(result.structured_content)
        if history.equipment is not None:
            result = await client.call_tool("get_open_tickets", arguments)
            if result.is_error:
                raise ValueError("get_open_tickets")
            tickets = OpenTickets.model_validate(result.structured_content)
            if history.equipment.id != equipment_id or tickets.equipment != history.equipment:
                raise ValueError("equipment_id")
            return EquipmentOverview(
                equipment=history.equipment, interventions=history.interventions, tickets=tickets.tickets,
            )
    raise HTTPException(status_code=404, detail="Équipement de démonstration introuvable.")


@router.post("/equipment/{equipment_id}/ticket-drafts", status_code=201)
def prepare_ticket(equipment_id: EquipmentId, details: TicketDetails, session: TechnicianSession) -> TicketDraft:
    if equipment_id not in DEMO_EQUIPMENT:
        raise HTTPException(status_code=404, detail="Équipement de démonstration introuvable.")
    try:
        draft = prepare_draft(equipment_id, details)
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=503, detail="Impossible d’enregistrer le brouillon.") from error
    record("ticket_draft", 201, session.username, str(draft.id))
    return draft


@router.post("/ticket-drafts/{draft_id}/approve")
async def approve_ticket(draft_id: UUID, approval: TicketApproval, session: TechnicianSession) -> Ticket:
    try:
        approved = await run_sync(approve_draft, draft_id)
    except (OSError, sqlite3.Error) as error:
        raise HTTPException(status_code=503, detail="Impossible d’enregistrer la validation.") from error
    if not approved:
        raise HTTPException(status_code=404, detail="Brouillon introuvable.")

    async with maintenance_client() as client:
        result = await client.call_tool("create_ticket", {"draft_id": str(draft_id)})
        if result.is_error:
            raise ValueError("create_ticket")
        ticket = Ticket.model_validate(result.structured_content)
    await run_sync(record, "ticket_approval", 200, session.username, ticket.id)
    return ticket
