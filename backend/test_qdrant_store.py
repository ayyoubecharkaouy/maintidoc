import io
import json
import os
import unittest
from array import array
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler

from backend import semantic
from backend.qdrant_store import QdrantError, QdrantIndex, qdrant_api_key


class FakeQdrant:
    def __init__(self):
        self.collections = {}
        self.writes = 0
        self.interrupt_ocr = False

    def open(self, request, timeout):
        _, _, name, *operation = urlsplit(request.full_url).path.split("/")
        method = request.get_method()
        body = json.loads(request.data) if request.data else {}
        if not operation and method == "PUT":
            self.collections.setdefault(name, {"payload_schema": {}, "points": {}})
            return self.response(True)
        if name not in self.collections:
            raise HTTPError(request.full_url, 404, "Not found", {}, io.BytesIO())

        collection = self.collections[name]
        points = collection["points"]
        if not operation and method == "GET":
            return self.response({"payload_schema": collection["payload_schema"]})
        if operation == ["index"] and method == "PUT":
            collection["payload_schema"][body["field_name"]] = body["field_schema"]
            return self.response({"status": "completed"})
        if operation == ["points"] and method == "PUT":
            if self.interrupt_ocr and name.endswith("-ocr"):
                raise URLError("Connexion interrompue")
            self.writes += 1
            points.update({point["id"]: point for point in body["points"]})
            return self.response({"status": "completed"})

        revision = body["filter"]["must"][0]["match"]["value"]
        selected = [point for point in points.values() if point["payload"]["revision"] == revision]
        if operation == ["points", "count"] and method == "POST":
            return self.response({"count": len(selected)})
        if operation == ["points", "query", "groups"] and method == "POST":
            by_page = {}
            for point in selected:
                score = sum(a * b for a, b in zip(point["vector"], body["query"], strict=True))
                page = point["payload"]["page"]
                if page not in by_page or score > by_page[page]["score"]:
                    by_page[page] = {"payload": point["payload"], "score": score}
            ranked = sorted(by_page.values(), key=lambda hit: -hit["score"])[:body["limit"]]
            return self.response({"groups": [{"hits": [hit]} for hit in ranked]})
        raise AssertionError((method, operation))

    @staticmethod
    def response(result):
        return io.BytesIO(json.dumps({"result": result}).encode())


class QdrantTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"QDRANT_API_KEY": "", "QDRANT_API_KEY_FILE": ""}))
        self.directory = TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.cache = Path(self.directory.name)
        (self.cache / "2.txt").write_text("Switch and storage", encoding="utf-8")
        self.pages = ["Serveurs et stockage", "Résumé du chapitre"]
        self.passages = list(semantic.document_passages(self.pages, self.cache))
        self.query = array("f", [1, 0])
        self.vectors = {
            fingerprint: array("f", [1, 0] if source == "image" else [0, 1])
            for _, source, _, fingerprint in self.passages
        }
        self.service = FakeQdrant()
        self.url = "http://127.0.0.1:6333"
        self.remote = QdrantIndex(self.url, semantic.MODEL, len(self.query), self.passages)
        self.enterContext(patch("backend.qdrant_store.urlopen", side_effect=self.service.open))

    def test_publish_resumes_and_keeps_document_revisions_separate(self):
        self.service.interrupt_ocr = True
        with self.assertRaises(QdrantError):
            self.remote.publish(self.vectors)
        self.assertFalse(self.remote.ready())

        self.service.interrupt_ocr = False
        self.remote.publish(self.vectors)
        self.assertTrue(self.remote.ready())

        self.assertEqual(self.service.writes, 2)
        self.remote.publish(self.vectors)
        self.assertEqual(self.service.writes, 2)
        self.assertEqual(self.remote.count("text"), 2)
        self.assertEqual(self.remote.count("image"), 1)

        other = QdrantIndex(self.url, semantic.MODEL, len(self.query), self.passages[1:])
        self.assertFalse(other.ready())
        other.publish(self.vectors)
        self.assertTrue(other.ready())
        self.assertTrue(self.remote.ready())
        self.assertEqual(other.count("text"), 1)

    def test_extended_fusion_preserves_order_of_the_first_five_pages(self):
        dense = [{"page": page, "source": "text", "excerpt": "Dense"} for page in range(1, 6)]
        lexical = [{"page": page, "source": "text", "excerpt": "Lexical"} for page in range(6, 11)]
        extended = semantic.fuse_results(dense, lexical, limit=10)
        self.assertEqual(len(extended), 10)
        self.assertEqual(extended[:5], semantic.fuse_results(dense, lexical))

    def test_search_reuses_sqlite_vectors_then_reads_qdrant(self):
        index = self.cache / "embeddings.sqlite3"
        with semantic.database(index) as connection:
            connection.executemany("INSERT INTO embeddings VALUES (?, ?)", (
                (fingerprint, vector.tobytes()) for fingerprint, vector in self.vectors.items()
            ))
        question = "Qu'est-ce qui relie les serveurs et le stockage ?"
        expected = semantic.rank_pages(self.pages, self.cache, index, self.query, question, False)
        with patch.object(semantic, "QDRANT_URL", self.url):
            self.assertEqual(semantic.rank_pages(self.pages, self.cache, index, self.query, question, False), expected)
            with patch.object(semantic, "stored_vectors", side_effect=AssertionError("Lecture de SQLite inattendue")):
                self.assertEqual(semantic.rank_pages(self.pages, self.cache, index, self.query, question, False), expected)
        self.assertEqual(self.remote.search(self.query, 5)[0]["source"], "image")

    def test_key_can_be_loaded_from_the_environment_or_a_secret_file(self):
        key_file = self.cache / "qdrant.key"
        key_file.write_text("cle-fictive-fichier\n", encoding="utf-8")
        with patch.dict(os.environ, {"QDRANT_API_KEY": "cle-fictive-env", "QDRANT_API_KEY_FILE": ""}):
            self.assertEqual(qdrant_api_key(), "cle-fictive-env")
            with patch.dict(os.environ, {"QDRANT_API_KEY_FILE": str(key_file)}):
                self.assertEqual(qdrant_api_key(), "cle-fictive-fichier")
                key_file.unlink()
                with self.assertRaisesRegex(QdrantError, "QDRANT_API_KEY_FILE"):
                    qdrant_api_key()

    def test_key_stays_with_the_original_request_and_out_of_error_details(self):
        key = "cle-fictive-qdrant"
        remote = QdrantIndex(self.url, semantic.MODEL, len(self.query), self.passages, api_key=key)

        def open_with_error(request, timeout):
            self.assertEqual(request.get_header("Api-key"), key)
            redirect = HTTPRedirectHandler().redirect_request(
                request, None, 302, "Found", {}, "https://example.invalid/",
            )
            self.assertFalse(redirect.has_header("Api-key"))
            error = json.dumps({"status": {"error": key}}).encode()
            raise HTTPError(request.full_url, 403, "Forbidden", {}, io.BytesIO(error))

        with patch("backend.qdrant_store.urlopen", side_effect=open_with_error):
            with self.assertRaises(QdrantError) as captured:
                remote.request("GET", "/collections")
        self.assertEqual(str(captured.exception), "Qdrant a renvoyé une erreur HTTP 403.")


if __name__ == "__main__":
    unittest.main()
