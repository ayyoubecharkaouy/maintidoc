import asyncio
import os
import sqlite3
from contextlib import closing
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import sys
from unittest import IsolatedAsyncioTestCase, skipUnless
from unittest.mock import patch
from uuid import uuid4

from httpx import ASGITransport, AsyncClient
from pydantic import TypeAdapter

from .main import app
from .maintenance_api import maintenance_client
from .maintenance_mcp import EquipmentId, get_equipment_history, get_open_tickets
from .maintenance_tickets import DATABASE_ENV


class MaintenanceTestCase(IsolatedAsyncioTestCase):
    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = str(Path(directory) / "tickets.sqlite3")
        self.enterContext(patch.dict(os.environ, {DATABASE_ENV: self.database}))


class DemoDataTests(MaintenanceTestCase):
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
class MaintenanceMCPTests(MaintenanceTestCase):
    async def test_server_advertises_ticket_creation_and_read_tools(self):
        from mcp import Client, StdioServerParameters

        server = StdioServerParameters(
            command=sys.executable, args=[str(Path(__file__).with_name("maintenance_mcp.py"))],
        )
        async with Client(server) as client:
            tools = (await client.list_tools()).tools
        annotations = {tool.name: tool.annotations for tool in tools}
        self.assertEqual(set(annotations), {"get_equipment_history", "get_open_tickets", "create_ticket"})
        self.assertTrue(annotations["get_equipment_history"].read_only_hint)
        self.assertTrue(annotations["get_open_tickets"].read_only_hint)
        self.assertFalse(annotations["create_ticket"].read_only_hint)
        self.assertTrue(annotations["create_ticket"].idempotent_hint)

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

    async def test_ticket_must_be_approved_and_concurrent_confirmation_is_idempotent(self):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            equipment = "/maintenance/equipment/san-array-001"
            response = await client.post(f"{equipment}/ticket-drafts", json={
                "title": "  Alerte stockage  ", "description": "Vérifier les journaux.",
            })
            self.assertEqual(response.status_code, 201, response.text)
            draft = response.json()
            self.assertEqual(draft["title"], "Alerte stockage")
            self.assertEqual(draft["equipment_id"], "SAN-ARRAY-001")

            async with maintenance_client() as mcp:
                result = await mcp.call_tool("create_ticket", {"draft_id": draft["id"]})
            self.assertTrue(result.is_error)
            self.assertEqual((await client.get(equipment)).json()["tickets"], [])

            url = f"/maintenance/ticket-drafts/{draft['id']}/approve"
            rejected = await client.post(url, json={"confirmed": False})
            self.assertEqual(rejected.status_code, 422, rejected.text)
            unknown = await client.post(f"/maintenance/ticket-drafts/{uuid4()}/approve", json={"confirmed": True})
            self.assertEqual(unknown.status_code, 404, unknown.text)
            confirmed, retried = await asyncio.gather(
                client.post(url, json={"confirmed": True}),
                client.post(url, json={"confirmed": True}),
            )
            self.assertEqual(confirmed.status_code, 200, confirmed.text)
            self.assertEqual(retried.status_code, 200, retried.text)
            ticket = confirmed.json()
            self.assertEqual(ticket, retried.json())
            self.assertEqual(ticket["status"], "open")
            self.assertEqual(ticket["description"], draft["description"])
            self.assertEqual((await client.get(equipment)).json()["tickets"], [ticket])

        with closing(sqlite3.connect(self.database)) as db:
            records = db.execute("SELECT prepared_at, approved_at, created_at FROM ticket_drafts").fetchall()
        self.assertEqual(len(records), 1)
        prepared, approved, created = records[0]
        self.assertLessEqual(prepared, approved)
        self.assertLessEqual(approved, created)
