import logging
import sys
from pathlib import Path
from typing import Literal

from anyio import fail_after
from fastapi import APIRouter, HTTPException

if __package__:
    from .maintenance_mcp import Equipment, EquipmentHistory, EquipmentId, OpenTickets, Ticket
else:
    from maintenance_mcp import Equipment, EquipmentHistory, EquipmentId, OpenTickets, Ticket


router = APIRouter(prefix="/maintenance")
logger = logging.getLogger(__name__)


class EquipmentOverview(EquipmentHistory):
    equipment: Equipment
    source: Literal["demo"] = "demo"
    tickets: list[Ticket]


@router.get("/equipment/{equipment_id}", response_model=EquipmentOverview)
async def equipment_overview(equipment_id: EquipmentId) -> EquipmentOverview:
    try:
        from mcp import Client, MCPError, StdioServerParameters
    except ImportError as error:
        raise HTTPException(status_code=503, detail="Installe les dépendances du backend pour activer MCP.") from error

    server = StdioServerParameters(
        command=sys.executable, args=[str(Path(__file__).with_name("maintenance_mcp.py"))],
    )
    arguments = {"equipment_id": equipment_id}
    try:
        with fail_after(10):
            async with Client(server) as client:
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
    except (OSError, TimeoutError, MCPError, ValueError, ExceptionGroup) as error:
        logger.warning("Échec de la consultation MCP (%s)", type(error).__name__)
        raise HTTPException(status_code=502, detail="Le service de maintenance MCP est indisponible.") from error

    raise HTTPException(status_code=404, detail="Équipement de démonstration introuvable.")
