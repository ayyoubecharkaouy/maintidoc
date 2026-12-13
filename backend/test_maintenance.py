from importlib.util import find_spec
from pathlib import Path
import sys
from unittest import IsolatedAsyncioTestCase, skipUnless

from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter

from .main import app
from .maintenance_mcp import EquipmentId, get_equipment_history, get_open_tickets


class DemoDataTests(IsolatedAsyncioTestCase):
    async def test_records_are_filtered_by_equipment_and_status(self):
        identifier = TypeAdapter(EquipmentId).validate_python(" san-sw-001 ")
        history = await get_equipment_history(identifier)
        tickets = await get_open_tickets(identifier)
        self.assertEqual(history.equipment.id, "SAN-SW-001")
        self.assertEqual(len(history.interventions), 2)
        self.assertEqual([ticket.id for ticket in tickets.tickets], ["TIC-001"])
        self.assertEqual((await get_open_tickets("SAN-ARRAY-001")).tickets, [])
        self.assertIsNone((await get_equipment_history("SAN-UNKNOWN")).equipment)

    async def test_api_rejects_invalid_identifiers(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            response = await client.get("/maintenance/equipment/SAN_SW_001")
        self.assertEqual(response.status_code, 422, response.text)


@skipUnless(find_spec("mcp"), "Le test MCP réel exige les dépendances de backend/requirements.txt")
class MaintenanceMCPTests(IsolatedAsyncioTestCase):
    async def test_server_advertises_both_read_only_tools(self):
        from mcp import Client, StdioServerParameters

        server = StdioServerParameters(
            command=sys.executable, args=[str(Path(__file__).with_name("maintenance_mcp.py"))],
        )
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
        self.assertEqual({tool.name for tool in tools}, {"get_equipment_history", "get_open_tickets"})
        self.assertTrue(all(tool.annotations.read_only_hint is True for tool in tools))

    async def test_api_reads_live_mcp_data_through_stdio(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            first = await client.get("/maintenance/equipment/san-sw-001")
            empty = await client.get("/maintenance/equipment/SAN-ARRAY-001")
            missing = await client.get("/maintenance/equipment/SAN-UNKNOWN")

        self.assertEqual(first.status_code, 200, first.text)
        result = first.json()
        self.assertEqual(result["source"], "demo")
        self.assertEqual(result["equipment"]["id"], "SAN-SW-001")
        self.assertEqual(len(result["interventions"]), 2)
        self.assertEqual([ticket["id"] for ticket in result["tickets"]], ["TIC-001"])
        self.assertEqual(empty.status_code, 200, empty.text)
        self.assertEqual(empty.json()["interventions"], [])
        self.assertEqual(empty.json()["tickets"], [])
        self.assertEqual(missing.status_code, 404, missing.text)
