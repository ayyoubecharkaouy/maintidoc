import json
import os
import re
import sqlite3
import textwrap
from array import array
from collections.abc import Iterator
from contextlib import closing, contextmanager
from hashlib import sha256
from math import isfinite
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from anyio.to_thread import run_sync

if __package__:
    from .lexical import lexical_ranking
    from .qdrant_store import Passage, QdrantError, QdrantIndex, qdrant_api_key
else:
    from lexical import lexical_ranking
    from qdrant_store import Passage, QdrantError, QdrantIndex, qdrant_api_key

MODEL = "qwen3-embedding:0.6b"
OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://127.0.0.1:11434").rstrip("/")
QDRANT_URL = os.environ.get("QDRANT_URL", "").strip().rstrip("/")
PASSAGE_LENGTH = 2400
BATCH_SIZE = 4
RESULT_LIMIT = 5
MAX_RESULTS = 2 * RESULT_LIMIT
RRF_CONSTANT = 60
CONTEXT_LENGTH = 1100
SECTION_HEADING = re.compile(r"^[ \t]*\d+(?:\.\d+)+[ \t]+(\S[^\n]*)", re.MULTILINE)
OLLAMA_REQUEST_TIMEOUT = 600
QUERY_CACHE_SIZE = 32


class OllamaError(Exception):
    pass


def ollama_error_message(error: HTTPError, model: str = MODEL) -> str:
    with error:
        if error.code == 404:
            return f"Le modèle est introuvable. Lance ollama pull {model}."
        try:
            payload = json.loads(error.read(8192)) if error.fp is not None else {}
        except (OSError, ValueError):
            payload = {}

    detail = payload.get("error", "") if isinstance(payload, dict) else ""
    if isinstance(detail, str) and "llama-server binary not found" in detail:
        return "L’installation d’Ollama est incomplète. Démarre Ollama depuis l’installation complète."
    if error.code == 499 or (isinstance(detail, str) and "timed out waiting for llama-server" in detail):
        return "Ollama a interrompu le chargement du modèle. Vérifie le serveur puis relance la recherche."
    return f"Ollama a renvoyé une erreur HTTP {error.code}. Consulte le journal d’Ollama."


def ollama_request(endpoint: str, payload: dict):
    request = Request(
        f"{OLLAMA_URL}{endpoint}",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=OLLAMA_REQUEST_TIMEOUT) as response:
            return json.load(response)
    except HTTPError as error:
        raise OllamaError(ollama_error_message(error, payload["model"])) from error
    except TimeoutError as error:
        raise OllamaError("Ollama a dépassé le délai de chargement ou d’analyse du modèle.") from error
    except OSError as error:
        raise OllamaError("Ollama ne répond pas. Démarre Ollama puis réessaie.") from error
    except ValueError as error:
        raise OllamaError("La réponse d’Ollama est illisible.") from error


def embed(texts: list[str]) -> list[array]:
    payload = ollama_request("/api/embed", {"model": MODEL, "input": texts})
    try:
        vectors = [array("f", values) for values in payload["embeddings"]]
        if len(vectors) != len(texts) or any(not vector or not all(map(isfinite, vector)) for vector in vectors):
            raise ValueError("Embeddings incomplets")
    except (KeyError, TypeError, ValueError, OverflowError) as error:
        raise OllamaError("Ollama a renvoyé des données incomplètes.") from error
    return vectors


def query_vector(query: str) -> array:
    instruction = "Given a maintenance question, retrieve passages from technical manuals that answer it."
    return embed([f"Instruct: {instruction}\nQuery: {query}"])[0]


async def prepare_query(state, query: str) -> None:
    try:
        async with state.embedding_limit:
            vector = await run_sync(query_vector, query, abandon_on_cancel=True)
    except OllamaError as error:
        state.query_jobs[query] = error
    else:
        state.query_vectors[query] = vector
        if len(state.query_vectors) > QUERY_CACHE_SIZE:
            state.query_vectors.popitem(last=False)
        state.query_jobs.pop(query, None)


@contextmanager
def database(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE IF NOT EXISTS embeddings (fingerprint TEXT PRIMARY KEY, vector BLOB NOT NULL)")
        yield connection


def save_vectors(path: Path, batch: list[tuple[str, str]]) -> None:
    vectors = embed([text for _, text in batch])
    rows = [(fingerprint, vector.tobytes()) for (fingerprint, _), vector in zip(batch, vectors, strict=True)]
    with database(path) as connection:
        connection.executemany("INSERT OR REPLACE INTO embeddings VALUES (?, ?)", rows)


def stored_vectors(index: Path) -> dict[str, array]:
    with database(index) as connection:
        return {
            fingerprint: array("f", raw)
            for fingerprint, raw in connection.execute("SELECT fingerprint, vector FROM embeddings")
        }


def document_passages(pages: list[str], cache: Path) -> Iterator[Passage]:
    for page, native_text in enumerate(pages, start=1):
        ocr = cache / f"{page}.txt"
        sources = [("text", native_text)]
        if ocr.is_file():
            sources.append(("image", ocr.read_text(encoding="utf-8")))

        for source, text in sources:
            for passage in textwrap.wrap(" ".join(text.split()), width=PASSAGE_LENGTH, break_on_hyphens=False):
                yield page, source, passage, sha256(passage.encode()).hexdigest()


def dense_ranking(query: array, passages: list[Passage], vectors: dict[str, array]) -> list[dict[str, int | str]]:
    best = {}
    for page, source, passage, fingerprint in passages:
        # Ollama returns vectors normalized to unit length.
        score = sum(left * right for left, right in zip(query, vectors[fingerprint], strict=True))
        if page not in best or score > best[page][0]:
            excerpt = passage[:230].rstrip()
            if len(passage) > 230:
                excerpt += "…"
            best[page] = (score, {"page": page, "excerpt": excerpt, "source": source})

    ranked = sorted(best.values(), key=lambda item: item[0], reverse=True)
    return [result for _, result in ranked[:RESULT_LIMIT]]


def rank_pages(
    pages: list[str], cache: Path, index: Path, query: array, question: str, ocr_pending: bool,
    limit: int = RESULT_LIMIT,
) -> tuple[list[dict[str, int | str]], list[tuple[str, str]], dict[str, int]]:
    passages = list(document_passages(pages, cache))
    distinct = {fingerprint: passage for _, _, passage, fingerprint in passages}
    total = len(distinct)
    remote = None
    if QDRANT_URL and passages and not ocr_pending:
        remote = QdrantIndex(QDRANT_URL, MODEL, len(query), passages, qdrant_api_key())

    if remote is not None and remote.ready():
        dense = remote.search(query, RESULT_LIMIT)
    else:
        vectors = stored_vectors(index)
        missing = [(fingerprint, text) for fingerprint, text in distinct.items()
                   if fingerprint not in vectors or len(vectors[fingerprint]) != len(query)]
        if missing or ocr_pending:
            return [], missing, {"indexed": total - len(missing), "total": total}
        if remote is not None:
            remote.publish(vectors)
            dense = remote.search(query, RESULT_LIMIT)
        else:
            dense = dense_ranking(query, passages, vectors)

    lexical = lexical_ranking(question, ((page, source, passage) for page, source, passage, _ in passages))
    hits = fuse_results(dense, lexical, max(limit, RESULT_LIMIT))
    if len(hits) > 1 and hits[0]["source"] == "text":
        context = section_order(question, source_contexts(pages, cache, hits[:RESULT_LIMIT]))
        first = context[0]["page"]
        hits.sort(key=lambda hit: hit["page"] != first)
    return hits[:limit], [], {"indexed": total, "total": total}


def fuse_results(
    dense: list[dict[str, int | str]], lexical: list[dict[str, int | str]],
    limit: int = RESULT_LIMIT,
) -> list[dict[str, int | str]]:
    scores = {}
    evidence = {}
    for ranking in (dense, lexical):
        for rank, result in enumerate(ranking[:RESULT_LIMIT], start=1):
            page = result["page"]
            scores[page] = scores.get(page, 0) + 1 / (RRF_CONSTANT + rank)
            evidence[page] = result

    pages = sorted(scores, key=scores.__getitem__, reverse=True)
    return [evidence[page] for page in pages[:limit]]


def section_openings(text: str) -> Iterator[tuple[str, str]]:
    for heading in SECTION_HEADING.finditer(text):
        title = " ".join(heading[1].split())
        paragraph = re.split(r"\n[ \t]*\n", text[heading.end():].lstrip(), maxsplit=1)[0]
        yield title, " ".join(paragraph.split())


def source_contexts(pages: list[str], cache: Path, hits: list[dict]) -> list[dict]:
    contexts = []
    for hit in hits:
        page, source, excerpt = hit["page"], hit["source"], hit["excerpt"]
        raw_text = pages[page - 1] if source == "text" else (cache / f"{page}.txt").read_text(encoding="utf-8")
        text = " ".join(raw_text.split())
        offset = text.find(excerpt.strip("…"))
        start = max(0, offset - 120)
        passage = text[start:start + CONTEXT_LENGTH] if offset >= 0 else excerpt
        sections = {}
        if source == "text":
            sections = {title: paragraph for title, paragraph in section_openings(raw_text) if title in passage}
        contexts.append({"page": page, "source": source, "text": passage, "sections": sections})
    return contexts


def section_order(question: str, contexts: list[dict]) -> list[dict]:
    if len(contexts) < 2 or contexts[0]["source"] == "image":
        return contexts

    # Promote a section heading only when its passage covers the question terms.
    matching_pages = {item["page"] for item in lexical_ranking(
        question, ((item["page"], item["source"], item["text"]) for item in contexts),
    )}
    matching_sections = lexical_ranking(question, (
        (item["page"], item["source"], heading)
        for item in contexts if item["page"] in matching_pages
        for heading in item["sections"]
    ))
    if not matching_sections:
        return contexts
    preferred = matching_sections[0]["page"]
    return sorted(contexts, key=lambda item: item["page"] != preferred)


async def index_passages(state, index: Path, passages: list[tuple[str, str]]) -> None:
    try:
        for offset in range(0, len(passages), BATCH_SIZE):
            async with state.embedding_limit:
                await run_sync(save_vectors, index, passages[offset:offset + BATCH_SIZE], abandon_on_cancel=True)
    except (OllamaError, OSError, sqlite3.Error) as error:
        state.embedding_jobs[index] = str(error) if isinstance(error, OllamaError) else "Impossible d’enregistrer les passages analysés."
    else:
        state.embedding_jobs.pop(index, None)


async def search(state, cache: Path, pages: list[str], query: str, *, ocr_pending: bool, limit: int = RESULT_LIMIT) -> dict:
    vector = state.query_vectors.get(query)
    if vector is None:
        if query not in state.query_jobs:
            state.query_jobs[query] = None
            state.tasks.start_soon(prepare_query, state, query)
        elif state.query_jobs[query] is not None:
            raise state.query_jobs.pop(query)

        return {"total": 0, "results": [], "semantic_status": "loading"}

    state.query_vectors.move_to_end(query)
    index = cache / f"{MODEL.replace(':', '-')}.sqlite3"
    try:
        results, missing, progress = await run_sync(rank_pages, pages, cache, index, vector, query, ocr_pending, limit)
    except QdrantError as error:
        return {"total": 0, "results": [], "semantic_status": "error", "semantic_error": str(error)}
    response = {
        "total": len(results), "results": results, "semantic_status": "ready", "semantic_progress": progress,
        "vector_store": "qdrant" if QDRANT_URL else "sqlite",
    }
    if not missing:
        return response

    job = state.embedding_jobs.get(index)
    if job is None:
        state.embedding_jobs[index] = "indexing"
        state.tasks.start_soon(index_passages, state, index, missing)
    elif job != "indexing":
        state.embedding_jobs.pop(index, None)
        return {**response, "semantic_status": "error", "semantic_error": job}

    return {**response, "semantic_status": "indexing"}
