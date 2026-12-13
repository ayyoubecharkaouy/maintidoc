import asyncio
import json
import os
import sqlite3
from contextlib import asynccontextmanager, closing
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
from .audit import audit_path
from .auth import COOKIE_NAME, DATABASE_ENV as AUTH_DATABASE_ENV, create_user
from .maintenance_api import maintenance_client
from .maintenance_mcp import EquipmentId, get_equipment_history, get_open_tickets
from .maintenance_tickets import DATABASE_ENV


class MaintenanceTestCase(IsolatedAsyncioTestCase):
    password = "mot de passe pour les tests"

    def setUp(self):
        directory = self.enterContext(TemporaryDirectory())
        self.database = str(Path(directory) / "tickets.sqlite3")
        self.enterContext(patch.dict(os.environ, {
            DATABASE_ENV: self.database,
            AUTH_DATABASE_ENV: str(Path(directory) / "accounts.sqlite3"),
            "MAINTIDOC_SECURE_COOKIES": "0",
        }))

    def audit_entries(self):
        return [json.loads(line) for line in audit_path().read_text(encoding="utf-8").splitlines()]

    @asynccontextmanager
    async def client(self, role=None):
        async with app.router.lifespan_context(app), AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            if role:
                create_user(role, self.password, role)
                response = await client.post("/auth/login", json={"username": role, "password": self.password},
                                             headers={"X-MaintiDoc-Login": "1"})
                self.assertEqual(response.status_code, 200, response.text)
                client.headers["X-CSRF-Token"] = response.json()["csrf_token"]
            yield client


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
        async with self.client("reader") as client:
            response = await client.get("/maintenance/equipment/SAN_SW_001")
        self.assertEqual(response.status_code, 422, response.text)


class MaintenanceAuthTests(MaintenanceTestCase):
    equipment = "/maintenance/equipment/SAN-SW-001"
    details = {"title": "Alerte", "description": "Consulter l’historique."}

    async def test_authentication_is_required_and_reader_cannot_write(self):
        async with self.client() as client:
            anonymous = await client.get(self.equipment)
            self.assertEqual(anonymous.status_code, 401)
            self.assertEqual((await client.post("/auth/login", json={})).status_code, 403)

        async with self.client("reader") as client:
            profile = await client.get("/auth/session")
            self.assertEqual(profile.json()["role"], "reader")
            self.assertEqual(profile.headers["Cache-Control"], "no-store")
            forbidden = await client.post(f"{self.equipment}/ticket-drafts", json=self.details)
            self.assertEqual(forbidden.status_code, 403)
            forbidden = await client.post(f"/maintenance/ticket-drafts/{uuid4()}/approve", json={"confirmed": True})
            self.assertEqual(forbidden.status_code, 403)
        denied = [entry for entry in self.audit_entries() if entry["event"] == "role_denied"]
        self.assertEqual([(entry["actor"], entry["status"]) for entry in denied], [("reader", 403)] * 2)

    async def test_session_cookie_csrf_and_logout(self):
        create_user("tech", self.password, "technician")
        async with self.client() as client:
            credentials = {"username": "tech", "password": self.password}
            login = await client.post("/auth/login", json=credentials, headers={"X-MaintiDoc-Login": "1"})
            self.assertEqual(login.status_code, 200, login.text)
            self.assertIn("HttpOnly", login.headers["Set-Cookie"])
            self.assertIn("SameSite=strict", login.headers["Set-Cookie"])
            token = client.cookies.get(COOKIE_NAME)
            self.assertNotIn(token, login.text)

            without_csrf = await client.post(f"{self.equipment}/ticket-drafts", json=self.details)
            self.assertEqual(without_csrf.status_code, 403)
            csrf = {"X-CSRF-Token": login.json()["csrf_token"]}
            draft = await client.post(f"{self.equipment}/ticket-drafts", json=self.details, headers=csrf)
            self.assertEqual(draft.status_code, 201, draft.text)
            self.assertEqual((await client.post("/auth/logout", headers=csrf)).status_code, 204)
            revoked = await client.get("/auth/session", headers={"Cookie": f"{COOKIE_NAME}={token}"})
            self.assertEqual(revoked.status_code, 401)
        self.assertEqual(
            [(entry["event"], entry["actor"], entry["resource"]) for entry in self.audit_entries()],
            [("login", "tech", None), ("ticket_draft", "tech", draft.json()["id"]), ("logout", "tech", None)],
        )
        journal = audit_path().read_text(encoding="utf-8")
        for secret in (self.password, token, login.json()["csrf_token"], self.details["title"]):
            self.assertNotIn(secret, journal)
        self.assertEqual(audit_path().stat().st_mode & 0o777, 0o600)

    async def test_password_is_checked_and_repeated_failures_are_limited(self):
        create_user("tech", self.password, "technician")
        headers = {"X-MaintiDoc-Login": "1"}
        async with self.client() as client:
            for _ in range(5):
                rejected = await client.post("/auth/login", headers=headers, json={
                    "username": "tech", "password": "mot de passe incorrect",
                })
                self.assertEqual(rejected.status_code, 401, rejected.text)
                self.assertNotIn("Set-Cookie", rejected.headers)
            limited = await client.post("/auth/login", headers=headers, json={
                "username": "tech", "password": self.password,
            })
            self.assertEqual(limited.status_code, 429, limited.text)
            self.assertIn("Retry-After", limited.headers)
        self.assertEqual([entry["status"] for entry in self.audit_entries()], [401] * 5 + [429])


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
        async with self.client("reader") as client:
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
        async with self.client("technician") as client:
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
        approvals = [entry for entry in self.audit_entries() if entry["event"] == "ticket_approval"]
        self.assertEqual([(entry["actor"], entry["resource"]) for entry in approvals], [("technician", ticket["id"])] * 2)
