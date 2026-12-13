from datetime import date
from typing import Annotated, Literal

from pydantic import BaseModel, StringConstraints


EquipmentId = Annotated[str, StringConstraints(strip_whitespace=True, to_upper=True, pattern=r"^[A-Za-z0-9-]{1,40}$")]


class Equipment(BaseModel):
    id: str
    name: str


class Intervention(BaseModel):
    date: date
    description: str


class Ticket(BaseModel):
    id: str
    title: str
    status: Literal["open", "in_progress", "closed"]


class EquipmentHistory(BaseModel):
    equipment: Equipment | None
    interventions: list[Intervention]


class OpenTickets(BaseModel):
    equipment: Equipment | None
    tickets: list[Ticket]


DEMO_EQUIPMENT = {
    "SAN-SW-001": Equipment(id="SAN-SW-001", name="Commutateur Fibre Channel"),
    "SAN-ARRAY-001": Equipment(id="SAN-ARRAY-001", name="Baie de stockage SAN"),
}
DEMO_HISTORY = {
    "SAN-SW-001": [
        Intervention(date=date(2026, 10, 7), description="Remplacement d’un module optique sur le port 12."),
        Intervention(date=date(2026, 9, 17), description="Sauvegarde de la configuration du commutateur."),
    ],
}
DEMO_TICKETS = {
    "SAN-SW-001": [
        Ticket(id="TIC-001", title="Erreurs intermittentes sur le port 12", status="in_progress"),
        Ticket(id="TIC-002", title="Sauvegarde de la configuration", status="closed"),
    ],
}


async def get_equipment_history(equipment_id: EquipmentId) -> EquipmentHistory:
    """Consulte l’historique d’un équipement dans le jeu de données de démonstration."""
    return EquipmentHistory(
        equipment=DEMO_EQUIPMENT.get(equipment_id),
        interventions=DEMO_HISTORY.get(equipment_id, []),
    )


async def get_open_tickets(equipment_id: EquipmentId) -> OpenTickets:
    """Liste les tickets ouverts ou en cours pour un équipement de démonstration."""
    return OpenTickets(
        equipment=DEMO_EQUIPMENT.get(equipment_id),
        tickets=[ticket for ticket in DEMO_TICKETS.get(equipment_id, []) if ticket.status != "closed"],
    )


def main():
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    server = MCPServer("MaintiDoc — maintenance de démonstration")
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=False)
    server.add_tool(get_equipment_history, annotations=read_only)
    server.add_tool(get_open_tickets, annotations=read_only)
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
