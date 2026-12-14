import json
import logging
import os
import re
import subprocess
from collections import OrderedDict
from contextlib import asynccontextmanager
from functools import lru_cache, partial
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Annotated, Literal
from uuid import UUID, uuid4

from anyio import CapacityLimiter, create_task_group, fail_after, open_file, run_process
from anyio.to_thread import run_sync
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

if __package__:
    from . import agent, answers, audit, auth, maintenance_api, reranker, semantic, workflow
    from .lexical import REFERENCE_BOUNDARY, REFERENCE_TOKEN, lexical_ranking
else:
    import agent
    import answers
    import audit
    import auth
    import maintenance_api
    import reranker
    import semantic
    import workflow
    from lexical import REFERENCE_BOUNDARY, REFERENCE_TOKEN, lexical_ranking

BACKEND_DIRECTORY = Path(__file__).resolve().parent
MANUAL_PATH = Path(os.getenv("MAINTIDOC_MANUAL_PATH", str(BACKEND_DIRECTORY.parent / "doc.pdf")))
UPLOAD_DIRECTORY = BACKEND_DIRECTORY / "uploads"
OCR_DIRECTORY = BACKEND_DIRECTORY / "ocr-cache"
MAX_PDF_SIZE = 50_000_000
SEARCH_RESULT_LIMIT = 20
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    async with create_task_group() as tasks:
        application.state.tasks = tasks
        application.state.ocr_jobs = {}
        application.state.ocr_limit = CapacityLimiter(1)
        application.state.login_limit = CapacityLimiter(2)
        application.state.embedding_jobs = {}
        application.state.embedding_limit = CapacityLimiter(1)
        application.state.query_jobs = {}
        application.state.query_vectors = OrderedDict()
        application.state.agent_jobs = set()
        application.state.agent_decisions = OrderedDict()
        application.state.answer_jobs = set()
        application.state.answers = OrderedDict()
        model_dir = os.getenv(reranker.MODEL_DIRECTORY_ENV, "").strip()
        application.state.reranker = reranker.Reranker(Path(model_dir).expanduser().resolve()) if model_dir else None
        application.state.reranker_limit = CapacityLimiter(1)
        yield
        tasks.cancel_scope.cancel()


app = FastAPI(title="MaintiDoc", lifespan=lifespan)
app.include_router(auth.router)
app.include_router(maintenance_api.router)


@app.get("/healthz", include_in_schema=False)
async def health() -> dict[str, str]:
    return {"status": "ok"}


PRIVATE_CACHE = {"Cache-Control": "private, no-store"}


async def private_response(response: Response) -> None:
    response.headers.update(PRIVATE_CACHE)


documents = APIRouter(dependencies=[Depends(auth.require_session), Depends(private_response)])
DocumentSession = Annotated[auth.Session, Depends(auth.require_session)]
UploadSession = Annotated[auth.Session, Depends(auth.require_csrf)]


def manual_pdf() -> Path:
    if not MANUAL_PATH.is_file():
        raise HTTPException(status_code=404, detail="Le fichier doc.pdf est introuvable.")

    return MANUAL_PATH


def extract_pages(path: Path) -> list[str]:
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", "-enc", "UTF-8", str(path), "-"],
            capture_output=True,
            encoding="utf-8",
            check=True,
            timeout=60,
        )
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail="Installe poppler-utils pour extraire le texte.") from error
    except subprocess.TimeoutExpired as error:
        raise HTTPException(status_code=504, detail="L’extraction du texte a pris trop de temps.") from error
    except subprocess.CalledProcessError as error:
        raise HTTPException(status_code=422, detail="Impossible d’extraire le texte de ce PDF.") from error

    return [page.strip() for page in result.stdout.removesuffix("\f").split("\f")]


def pdf_version(path: Path) -> tuple[Path, int, int, int]:
    stat = path.stat()
    return path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@lru_cache(maxsize=2)
def manual_pages(version: tuple[Path, int, int, int]) -> list[str]:
    return extract_pages(version[0])


def image_cache(path: Path) -> Path:
    return OCR_DIRECTORY / sha256(repr(pdf_version(path)).encode()).hexdigest()


def image_rows(inventory: str) -> list[list[str]]:
    rows = (line.split() for line in inventory.splitlines()[2:])
    return [row for row in rows if len(row) > 2 and row[2] == "image"]


async def index_images(application: FastAPI, path: Path, cache: Path):
    jobs = application.state.ocr_jobs
    try:
        async with application.state.ocr_limit:
            cache.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(prefix="maintidoc-ocr-") as directory:
                working = Path(directory)
                prefix = working / "image"
                with fail_after(60):
                    inventory = await run_process(["pdfimages", "-list", str(path)])
                pages: dict[int, list[str]] = {}
                sources: dict[tuple[str, ...], str] = {}
                for row in image_rows(inventory.stdout.decode()):
                    page, index = int(row[0]), int(row[1])
                    if (cache / f"{page}.txt").is_file():
                        continue
                    object_id = tuple(row[10:12])
                    image = f"{prefix}-{index:03d}.png"
                    if len(object_id) == 2 and all(part.isdecimal() for part in object_id):
                        image = sources.setdefault(object_id, image)
                    pages.setdefault(page, []).append(image)

                if pages:
                    with fail_after(90):
                        await run_process(["pdfimages", "-png", str(path), str(prefix)])
                    manifest = working / "pages.json"
                    manifest.write_text(json.dumps(pages), encoding="utf-8")
                    with fail_after(900):
                        await run_process(["node", str(BACKEND_DIRECTORY / "ocr.mjs"), "--index", str(manifest), str(cache)])

                if image_cache(path) != cache:
                    raise OSError("Le PDF a changé pendant l’OCR.")
                (cache / "complete").touch()
    except (OSError, subprocess.SubprocessError, TimeoutError, ValueError) as error:
        jobs[cache] = "error"
        logger.warning("Échec de la lecture des images de %s (%s)", path.name, type(error).__name__)
    else:
        jobs.pop(cache, None)


def start_image_index(application: FastAPI, path: Path, cache: Path) -> str:
    if (cache / "complete").is_file():
        return "ready"

    jobs = application.state.ocr_jobs
    if cache not in jobs:
        jobs[cache] = "indexing"
        application.state.tasks.start_soon(index_images, application, path, cache)
    return jobs[cache]


def extract_image_text(path: Path, page_number: int, *, detail: bool = False) -> str:
    number = str(page_number)
    pdf_images = ["pdfimages", "-f", number, "-l", number]
    inventory = subprocess.run(
        [*pdf_images, "-list", str(path)], capture_output=True, text=True, check=True, timeout=15,
    )
    images = [int(row[1]) for row in image_rows(inventory.stdout)]
    if not images:
        return ""

    with TemporaryDirectory(prefix="maintidoc-ocr-") as directory:
        prefix = Path(directory) / "image"
        subprocess.run(
            [*pdf_images, "-png", str(path), str(prefix)], capture_output=True, check=True, timeout=30,
        )
        image_paths = [f"{prefix}-{index:03d}.png" for index in images]
        command = ["node", str(BACKEND_DIRECTORY / "ocr.mjs")]
        if detail:
            command.append("--detail")
        result = subprocess.run(
            [*command, *image_paths],
            capture_output=True, encoding="utf-8", check=True, timeout=60,
        )

    return result.stdout.strip()


def diagram_details(path: Path, cache: Path, page_number: int) -> dict:
    stored = cache / f"{page_number}.detail.json"
    try:
        if stored.is_file():
            return json.loads(stored.read_text(encoding="utf-8"))

        raw = extract_image_text(path, page_number, detail=True)
        if not raw:
            return {}
        details = json.loads(raw)
        if image_cache(path) != cache:
            return {}
        cache.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=cache) as temporary:
            pending = Path(temporary) / "detail.json"
            pending.write_text(raw, encoding="utf-8")
            pending.replace(stored)
        return details
    except (OSError, subprocess.SubprocessError, ValueError) as error:
        logger.warning("Lecture détaillée de l’image en échec, page %s (%s)", page_number, type(error).__name__)
        return {}


def page_image_text(path: Path, page_number: int) -> str:
    cache = image_cache(path)
    stored = cache / f"{page_number}.txt"
    if stored.is_file():
        return stored.read_text(encoding="utf-8")
    if (cache / "complete").is_file():
        return ""

    text = extract_image_text(path, page_number)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as temporary:
        pending = Path(temporary) / "page.txt"
        pending.write_text(text, encoding="utf-8")
        pending.replace(stored)
    return text


def page_response(path: Path, pages: list[str], page_number: int) -> dict[str, int | str]:
    if not 1 <= page_number <= len(pages):
        raise HTTPException(status_code=404, detail="Cette page n’existe pas dans le PDF.")

    response = {"page": page_number, "page_count": len(pages), "text": pages[page_number - 1], "image_text": ""}
    try:
        response["image_text"] = page_image_text(path, page_number)
    except (OSError, subprocess.SubprocessError):
        response["image_error"] = "Le texte des images n’a pas pu être lu."

    return response


def upload_paths(document_id: UUID) -> tuple[Path, Path]:
    directory = UPLOAD_DIRECTORY / document_id.hex
    if directory.is_dir():
        return directory / "document.pdf", directory / "owner.txt"
    return directory.with_suffix(".pdf"), directory.with_suffix(".owner")


def uploaded_pdf(document_id: UUID, session: DocumentSession) -> Path:
    path, owner = upload_paths(document_id)
    try:
        if owner.read_text(encoding="utf-8") == session.username and path.is_file():
            return path
    except (FileNotFoundError, UnicodeError):
        pass
    audit.record("pdf_access_denied", 404, session.username, str(document_id))
    raise HTTPException(status_code=404, detail="Ce PDF est introuvable.", headers=PRIVATE_CACHE)


UploadedPDF = Annotated[Path, Depends(uploaded_pdf)]


def uploaded_pages(path: Path, document_id: UUID) -> list[str]:
    saved_pages = UPLOAD_DIRECTORY / document_id.hex / "pages.json"
    if saved_pages.is_file():
        return json.loads(saved_pages.read_text(encoding="utf-8"))

    return extract_pages(path)


def reference_pattern(query: str) -> re.Pattern[str] | None:
    references = [
        re.escape(token) for token in REFERENCE_TOKEN.findall(query)
        if any(character.isdigit() for character in token) and any(character.isalpha() for character in token)
    ]
    if references:
        return re.compile(REFERENCE_BOUNDARY.format("|".join(references)), re.IGNORECASE)
    return None


def search_pages(
    pages: list[str], pattern: re.Pattern[str], cache: Path, limit: int = SEARCH_RESULT_LIMIT,
) -> dict:
    results = []
    total = 0

    for number, page in enumerate(pages, start=1):
        text = " ".join(page.split())
        match = pattern.search(text)
        source = "text"
        if not match:
            stored = cache / f"{number}.txt"
            if stored.is_file():
                text = " ".join(stored.read_text(encoding="utf-8").split())
                match = pattern.search(text)
                source = "image"
        if not match:
            continue

        total += 1
        if len(results) == limit:
            continue

        start = max(0, match.start() - 45)
        stop = min(len(text), match.end() + 75)
        excerpt = text[start:stop]
        if start:
            excerpt = "…" + excerpt
        if stop < len(text):
            excerpt += "…"
        results.append({"page": number, "excerpt": excerpt, "source": source})

    return {"total": total, "results": results}


def hits_on_page(text: str, cache: Path, page: int, query: str, reference: re.Pattern[str] | None) -> list[dict]:
    sources = [(page, "text", " ".join(text.split()))]
    image = cache / f"{page}.txt"
    if image.is_file():
        image_text = " ".join(image.read_text(encoding="utf-8").split())
        if image_text and reference is None and answers.asks_about_image(query):
            return [{"page": page, "source": "image", "excerpt": image_text[:230].rstrip()}]
        if image_text:
            sources.append((page, "image", image_text))
    if reference is not None:
        for _, source, passage in sources:
            match = reference.search(passage)
            if match:
                start = max(0, match.start() - 45)
                stop = min(len(passage), match.end() + 75)
                return [{"page": page, "source": source, "excerpt": passage[start:stop].strip()}]
        return []

    ranked = lexical_ranking(query, sources)
    if ranked:
        return ranked[:1]
    for _, source, passage in sources:
        if passage:
            return [{"page": page, "source": source, "excerpt": passage[:230].rstrip()}]
    return []


async def search_document(
    application: FastAPI, path: Path, pages: list[str], query: str, mode: Literal["keyword", "semantic"],
    *, answer: bool = False, limit: int | None = None,
) -> dict:
    query = query.strip()
    if not query:
        detail = "Saisis une question." if mode == "semantic" else "Saisis un mot-clé."
        raise HTTPException(status_code=422, detail=detail)

    cache = image_cache(path)
    if mode == "keyword":
        status = start_image_index(application, path, cache)
        pattern = re.compile(re.escape(" ".join(query.split())), re.IGNORECASE)
        results = await run_sync(search_pages, pages, pattern, cache, limit or SEARCH_RESULT_LIMIT)
        return {**results, "ocr_status": status}

    result_limit = limit or semantic.RESULT_LIMIT

    async def retrieve(pattern: re.Pattern[str] | None) -> dict:
        status = start_image_index(application, path, cache)
        if pattern is not None:
            results = await run_sync(search_pages, pages, pattern, cache, result_limit)
            results = {**results, "semantic_status": "ready", "vector_store": None}
        else:
            ranker = application.state.reranker
            try:
                results = await semantic.search(
                    application.state, cache, pages, query, ocr_pending=status == "indexing",
                    limit=semantic.MAX_RESULTS if ranker else result_limit,
                )
            except semantic.OllamaError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
            if ranker and results["semantic_status"] == "ready":
                hits = results["results"]
                if len(hits) > 1:
                    try:
                        ranked = await run_sync(ranker.rank, query, pages, cache, hits, limiter=application.state.reranker_limit)
                    except (ImportError, OSError, RuntimeError, ValueError) as error:
                        logger.warning("Reclassement indisponible (%s)", type(error).__name__)
                        ranked = None
                    results = {**results, "reranker": "applied" if ranked is not None else "fallback"}
                    hits = ranked if ranked is not None else hits
                results = {**results, "total": min(len(hits), result_limit), "results": hits[:result_limit]}
        return {**results, "ocr_status": status}

    reference = reference_pattern(query)
    requested = agent.requested_page(query) if answer else None
    page = requested if requested is not None and 1 <= requested <= len(pages) else None
    clarification = None
    if requested is not None and page is None:
        clarification = f"Le PDF compte {len(pages)} pages. Quel numéro veux-tu consulter ?"

    async def retrieve_page(number: int) -> dict:
        status = start_image_index(application, path, cache)
        hits = await run_sync(hits_on_page, pages[number - 1], cache, number, query, reference)
        return {"total": len(hits), "results": hits, "semantic_status": "ready", "ocr_status": status, "vector_store": None}

    def respond(hits: list[dict]) -> dict:
        return answers.answer_for(
            application.state, query, pages, cache, hits[:semantic.RESULT_LIMIT],
            read_image_detail=partial(diagram_details, path, cache),
        )
    context = workflow.SearchContext(
        hybrid=partial(retrieve, None),
        reference=partial(retrieve, reference) if reference is not None and requested is None else None,
        respond=respond if answer else None,
        plan=partial(agent.decision_for, application.state, query, page) if answer else None,
        read_page=partial(retrieve_page, page) if page is not None else None,
        clarification=clarification,
    )
    result = await workflow.run_search(query, context)
    return {**result, "result_limit": result_limit}


def pdf_response(path: Path, filename: str) -> FileResponse:
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=filename,
        content_disposition_type="inline",
        headers=PRIVATE_CACHE,
    )


@documents.head("/document", include_in_schema=False)
@documents.get("/document", response_class=FileResponse)
def get_document() -> FileResponse:
    path = manual_pdf()
    return pdf_response(path, path.name)


@documents.get("/document/pages/{page_number}")
def get_manual_page(page_number: int) -> dict[str, int | str]:
    path = manual_pdf()
    return page_response(path, manual_pages(pdf_version(path)), page_number)


@documents.get("/document/search")
async def search_manual(
    request: Request, q: str = Query(min_length=1, max_length=160), mode: Literal["keyword", "semantic"] = "keyword",
    answer: bool = False, limit: int | None = Query(default=None, ge=1, le=semantic.MAX_RESULTS),
) -> dict:
    path = manual_pdf()
    pages = await run_sync(manual_pages, pdf_version(path))
    return await search_document(request.app, path, pages, q, mode, answer=answer, limit=limit)


@documents.post("/documents", status_code=201)
async def upload_document(request: Request, session: UploadSession) -> dict[str, int | str]:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Choisis un fichier PDF.")

    content_length = request.headers.get("content-length", "")
    if content_length.isdecimal() and int(content_length) > MAX_PDF_SIZE:
        raise HTTPException(status_code=413, detail="Le PDF dépasse 50 Mo.")

    document_id = uuid4()
    size = 0
    header = bytearray()
    UPLOAD_DIRECTORY.mkdir(exist_ok=True, mode=0o700)

    with TemporaryDirectory(dir=UPLOAD_DIRECTORY) as temporary:
        staged = Path(temporary) / "upload"
        staged.mkdir(mode=0o700)
        pdf_path = staged / "document.pdf"
        async with await open_file(pdf_path, "wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_PDF_SIZE:
                    raise HTTPException(status_code=413, detail="Le PDF dépasse 50 Mo.")
                if len(header) < 1024:
                    header.extend(chunk[: 1024 - len(header)])
                await file.write(chunk)

        if b"%PDF-" not in header:
            raise HTTPException(status_code=415, detail="Le fichier n’est pas un PDF valide.")

        pages = await run_sync(extract_pages, pdf_path)
        async with await open_file(staged / "pages.json", "w", encoding="utf-8") as file:
            await file.write(json.dumps(pages, ensure_ascii=False))
        async with await open_file(staged / "owner.txt", "w", encoding="utf-8") as file:
            await file.write(session.username)
        destination = UPLOAD_DIRECTORY / document_id.hex
        staged.rename(destination)

    await run_sync(audit.record, "pdf_upload", 201, session.username, str(document_id))
    path = destination / "document.pdf"
    start_image_index(request.app, path, image_cache(path))
    return {"id": str(document_id), "page_count": len(pages)}


@documents.head("/documents/{document_id}", include_in_schema=False)
@documents.get("/documents/{document_id}", response_class=FileResponse)
def get_uploaded_document(path: UploadedPDF) -> FileResponse:
    return pdf_response(path, "document.pdf")


@documents.get("/documents/{document_id}/pages/{page_number}")
def get_uploaded_page(document_id: UUID, page_number: int, path: UploadedPDF) -> dict[str, int | str]:
    return page_response(path, uploaded_pages(path, document_id), page_number)


@documents.get("/documents/{document_id}/search")
async def search_uploaded_document(
    request: Request, document_id: UUID, path: UploadedPDF, q: str = Query(min_length=1, max_length=160),
    mode: Literal["keyword", "semantic"] = "keyword", answer: bool = False,
    limit: int | None = Query(default=None, ge=1, le=semantic.MAX_RESULTS),
) -> dict:
    pages = await run_sync(uploaded_pages, path, document_id)
    return await search_document(request.app, path, pages, q, mode, answer=answer, limit=limit)


app.include_router(documents)
