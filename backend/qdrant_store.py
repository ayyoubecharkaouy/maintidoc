import json
import os
import re
from array import array
from hashlib import sha256
from itertools import islice
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen
from uuid import NAMESPACE_URL, uuid5


Passage = tuple[int, str, str, str]
SOURCES = {"text": "text", "image": "ocr"}
BATCH_SIZE = 64


class QdrantError(Exception):
    pass


def qdrant_api_key() -> str:
    filename = os.getenv("QDRANT_API_KEY_FILE")
    if filename:
        try:
            key = Path(filename).expanduser().read_text(encoding="utf-8").strip()
        except (OSError, UnicodeError) as error:
            raise QdrantError("Impossible de lire le fichier indiqué par QDRANT_API_KEY_FILE.") from error
        if not key:
            raise QdrantError("Le fichier indiqué par QDRANT_API_KEY_FILE est vide.")
    else:
        key = os.getenv("QDRANT_API_KEY", "").strip()
    if key and (not key.isascii() or not key.isprintable()):
        raise QdrantError("La clé Qdrant doit tenir sur une seule ligne de caractères ASCII imprimables.")
    return key


class QdrantIndex:
    def __init__(self, url: str, model: str, dimension: int, passages: list[Passage], api_key: str = ""):
        self.url = url.rstrip("/")
        self.api_key = api_key
        self.dimension = dimension
        name = re.sub(r"[^a-z0-9]+", "-", model.casefold()).strip("-")
        self.collections = {source: f"maintidoc-{name}-{dimension}-{suffix}" for source, suffix in SOURCES.items()}
        self.passages: dict[str, dict[tuple[int, str], str]] = {source: {} for source in SOURCES}
        revision = sha256()
        for page, source, passage, fingerprint in passages:
            self.passages[source][page, fingerprint] = passage
            revision.update(f"{source}/{page}/{fingerprint}\n".encode())
        self.revision = revision.hexdigest()
        self.filter = {"must": [{"key": "revision", "match": {"value": self.revision}}]}

    def request(self, method: str, path: str, payload: dict | None = None, *, allow: int = 0):
        data = json.dumps(payload, allow_nan=False).encode() if payload is not None else None
        request = Request(f"{self.url}{path}", data=data, headers={"Content-Type": "application/json"}, method=method)
        if self.api_key:
            request.add_unredirected_header("Api-key", self.api_key)
        try:
            with urlopen(request, timeout=30) as response:
                return json.load(response)["result"]
        except HTTPError as error:
            with error:
                if error.code == allow:
                    return None
            raise QdrantError(f"Qdrant a renvoyé une erreur HTTP {error.code}.") from error
        except OSError as error:
            raise QdrantError("Qdrant est inaccessible. Vérifie le service et QDRANT_URL.") from error
        except (KeyError, TypeError, ValueError) as error:
            raise QdrantError("La réponse de Qdrant est illisible.") from error

    def count(self, source: str) -> int:
        path = f"/collections/{self.collections[source]}/points/count"
        result = self.request("POST", path, {"filter": self.filter, "exact": True}, allow=404)
        return result["count"] if result is not None else 0

    def ready(self) -> bool:
        return all(self.count(source) == len(items) for source, items in self.passages.items() if items)

    def publish(self, vectors: dict[str, array]) -> None:
        for source, items in self.passages.items():
            if not items or self.count(source) == len(items):
                continue
            collection = f"/collections/{self.collections[source]}"
            info = self.request("GET", collection, allow=404)
            if info is None:
                try:
                    self.request("PUT", collection, {"vectors": {"size": self.dimension, "distance": "Cosine"}}, allow=409)
                except QdrantError:
                    info = self.request("GET", collection, allow=404)
                    if info is None:
                        raise
            schema = info.get("payload_schema", {}) if info is not None else {}
            for field, field_type in (("revision", "keyword"), ("page", "integer")):
                if field not in schema:
                    self.request("PUT", f"{collection}/index?wait=true", {"field_name": field, "field_schema": field_type})

            entries = iter(items)
            while batch := list(islice(entries, BATCH_SIZE)):
                points = [
                    {
                        "id": str(uuid5(NAMESPACE_URL, f"maintidoc/{self.revision}/{source}/{page}/{fingerprint}")),
                        "vector": vectors[fingerprint].tolist(),
                        "payload": {"page": page, "source": source, "revision": self.revision, "fingerprint": fingerprint},
                    }
                    for page, fingerprint in batch
                ]
                self.request("PUT", f"{collection}/points?wait=true", {"points": points})
            if self.count(source) != len(items):
                raise QdrantError("Le nombre de passages publiés dans Qdrant est incomplet.")

    def search(self, query: array, limit: int) -> list[dict[str, int | str]]:
        ranked = {}
        for source, items in self.passages.items():
            if not items:
                continue
            path = f"/collections/{self.collections[source]}/points/query/groups"
            result = self.request("POST", path, {
                "query": query.tolist(), "filter": self.filter, "group_by": "page", "group_size": 1,
                "limit": limit, "params": {"exact": True}, "with_payload": ["page", "fingerprint"],
            })
            try:
                for group in result["groups"]:
                    hit = group["hits"][0]
                    page = hit["payload"]["page"]
                    passage = items[page, hit["payload"]["fingerprint"]]
                    score = hit["score"]
                    if page not in ranked or score > ranked[page][0]:
                        excerpt = passage[:230].rstrip() + ("…" if len(passage) > 230 else "")
                        ranked[page] = (score, {"page": page, "excerpt": excerpt, "source": source})
            except (IndexError, KeyError, TypeError) as error:
                raise QdrantError("Qdrant a renvoyé un passage inconnu.") from error

        ordered = sorted(ranked.values(), key=lambda item: (-item[0], item[1]["page"]))
        return [hit for _, hit in ordered[:limit]]
