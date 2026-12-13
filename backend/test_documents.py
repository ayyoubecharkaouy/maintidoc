import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase
from unittest.mock import patch
from uuid import uuid4

from httpx import ASGITransport, AsyncClient

from . import audit, auth, main
from .claim_document import claim_document


class DocumentAccessTests(IsolatedAsyncioTestCase):
    password = "mot de passe pour les tests PDF"
    pdf = b"%PDF-1.5\ncontenu de test\n"

    def setUp(self):
        directory = Path(self.enterContext(TemporaryDirectory()))
        self.uploads = directory / "uploads"
        self.manual = directory / "doc.pdf"
        self.manual.write_bytes(self.pdf)
        self.enterContext(patch.dict(os.environ, {
            auth.DATABASE_ENV: str(directory / "accounts.sqlite3"),
            "MAINTIDOC_SECURE_COOKIES": "0",
        }))
        self.enterContext(patch.multiple(
            main, UPLOAD_DIRECTORY=self.uploads, MANUAL_PATH=self.manual, OCR_DIRECTORY=directory / "ocr",
        ))
        self.enterContext(patch.object(main, "extract_pages", return_value=["Ce manuel présente le stockage SAN."]))
        self.enterContext(patch.object(main, "page_image_text", return_value=""))
        self.enterContext(patch.object(main, "start_image_index", return_value="ready"))

    async def login(self, client, username):
        response = await client.post(
            "/auth/login", json={"username": username, "password": self.password},
            headers={"X-MaintiDoc-Login": "1"},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return {"X-CSRF-Token": response.json()["csrf_token"], "Content-Type": "application/pdf"}

    def client(self):
        return AsyncClient(transport=ASGITransport(app=main.app), base_url="http://test")

    async def check_reads(self, client, base, expected_status):
        for method, suffix in (("GET", ""), ("HEAD", ""), ("GET", "/pages/1"), ("GET", "/search?q=stockage")):
            with self.subTest(method=method, suffix=suffix, status=expected_status):
                response = await client.request(method, base + suffix)
                self.assertEqual(response.status_code, expected_status, response.text)
                self.assertIn("no-store", response.headers["Cache-Control"])

    async def test_container_health_check_is_public(self):
        async with self.client() as client:
            response = await client.get("/healthz")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    async def test_uses_session_and_ownership_for_every_pdf_route(self):
        auth.create_user("proprietaire", self.password, "reader")
        auth.create_user("autre", self.password, "technician")
        async with main.app.router.lifespan_context(main.app), self.client() as owner, self.client() as other:
            await self.check_reads(owner, "/document", 401)
            anonymous = await owner.post("/documents", content=self.pdf, headers={"Content-Type": "application/pdf"})
            self.assertEqual(anonymous.status_code, 401)

            upload_headers = await self.login(owner, "proprietaire")
            await self.check_reads(owner, "/document", 200)
            rejected = await owner.post("/documents", content=self.pdf, headers={"Content-Type": "application/pdf"})
            self.assertEqual(rejected.status_code, 403)
            upload = await owner.post("/documents", content=self.pdf, headers=upload_headers)
            self.assertEqual(upload.status_code, 201, upload.text)
            base = f"/documents/{upload.json()['id']}"
            await self.check_reads(owner, base, 200)
            partial = await owner.get(base, headers={"Range": "bytes=0-3"})
            self.assertEqual(partial.status_code, 206)
            self.assertEqual(partial.content, b"%PDF")
            self.assertIn("no-store", partial.headers["Cache-Control"])

            await self.check_reads(other, base, 401)
            await self.login(other, "autre")
            await self.check_reads(other, "/document", 200)
            await self.check_reads(other, base, 404)

        log = audit.audit_path().read_text(encoding="utf-8")
        entries = [json.loads(line) for line in log.splitlines()]
        uploads = [entry for entry in entries if entry["event"] == "pdf_upload"]
        self.assertEqual([(entry["actor"], entry["resource"]) for entry in uploads], [("proprietaire", upload.json()["id"])])
        self.assertEqual([entry["actor"] for entry in entries if entry["event"] == "pdf_access_denied"], ["autre"] * 4)
        self.assertNotIn("q=stockage", log)
        self.assertNotIn("contenu de test", log)

    async def test_legacy_upload_requires_an_explicit_owner(self):
        auth.create_user("proprietaire", self.password, "reader")
        auth.create_user("autre", self.password, "technician")
        document_id = uuid4()
        self.uploads.mkdir()
        (self.uploads / f"{document_id.hex}.pdf").write_bytes(self.pdf)
        async with main.app.router.lifespan_context(main.app), self.client() as client:
            await self.login(client, "proprietaire")
            base = f"/documents/{document_id}"
            await self.check_reads(client, base, 404)
            claim_document(document_id, "proprietaire")
            claim_document(document_id, "proprietaire")
            with self.assertRaisesRegex(ValueError, "déjà rattaché"):
                claim_document(document_id, "autre")
            await self.check_reads(client, base, 200)

    async def test_extended_search_returns_ten_and_preserves_the_default_prefix(self):
        auth.create_user("proprietaire", self.password, "reader")
        pages = [f"Page {page}. Référence EXAMPLE-CABLE-987." for page in range(1, 12)]
        async with main.app.router.lifespan_context(main.app), self.client() as client:
            await self.login(client, "proprietaire")
            query = {"q": "Document EXAMPLE-CABLE-987", "mode": "semantic"}
            with patch.object(main, "manual_pages", return_value=pages):
                default = await client.get("/document/search", params=query)
                extended = await client.get("/document/search", params={**query, "limit": 10})
                invalid = await client.get("/document/search", params={**query, "limit": 11})
        self.assertEqual(default.status_code, 200, default.text)
        self.assertEqual(extended.status_code, 200, extended.text)
        self.assertEqual(len(default.json()["results"]), 5)
        self.assertEqual(len(extended.json()["results"]), 10)
        self.assertEqual(default.json()["result_limit"], 5)
        self.assertEqual(extended.json()["result_limit"], 10)
        self.assertEqual(extended.json()["results"][:5], default.json()["results"])
        self.assertEqual(invalid.status_code, 422)
