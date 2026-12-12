import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from anyio import open_file
from anyio.to_thread import run_sync
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse

app = FastAPI(title="MaintiDoc")
BACKEND_DIRECTORY = Path(__file__).resolve().parent
MANUAL_PATH = BACKEND_DIRECTORY.parent / "doc.pdf"
UPLOAD_DIRECTORY = BACKEND_DIRECTORY / "uploads"
MAX_PDF_SIZE = 50_000_000
SEARCH_RESULT_LIMIT = 20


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


def extract_image_text(path: Path, page_number: int) -> str:
    number = str(page_number)
    pdf_images = ["pdfimages", "-f", number, "-l", number]
    inventory = subprocess.run(
        [*pdf_images, "-list", str(path)], capture_output=True, text=True, check=True, timeout=15,
    )
    images = []
    for row in inventory.stdout.splitlines()[2:]:
        columns = row.split()
        if len(columns) > 2 and columns[2] == "image":
            images.append(int(columns[1]))
    if not images:
        return ""

    with TemporaryDirectory(prefix="maintidoc-ocr-") as directory:
        prefix = Path(directory) / "image"
        subprocess.run(
            [*pdf_images, "-png", str(path), str(prefix)], capture_output=True, check=True, timeout=30,
        )
        image_paths = [f"{prefix}-{index:03d}.png" for index in images]
        result = subprocess.run(
            ["node", str(BACKEND_DIRECTORY / "ocr.mjs"), *image_paths],
            capture_output=True, encoding="utf-8", check=True, timeout=60,
        )

    return result.stdout.strip()


def page_response(path: Path, pages: list[str], page_number: int) -> dict[str, int | str]:
    if not 1 <= page_number <= len(pages):
        raise HTTPException(status_code=404, detail="Cette page n’existe pas dans le PDF.")

    response = {"page": page_number, "page_count": len(pages), "text": pages[page_number - 1], "image_text": ""}
    try:
        response["image_text"] = extract_image_text(path, page_number)
    except (OSError, subprocess.SubprocessError):
        response["image_error"] = "Le texte des images n’a pas pu être lu."

    return response


def uploaded_pdf(document_id: UUID) -> Path:
    directory = UPLOAD_DIRECTORY / document_id.hex
    path = directory / "document.pdf" if directory.is_dir() else directory.with_suffix(".pdf")
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Ce PDF est introuvable.")

    return path


def uploaded_pages(path: Path, document_id: UUID) -> list[str]:
    saved_pages = UPLOAD_DIRECTORY / document_id.hex / "pages.json"
    if saved_pages.is_file():
        return json.loads(saved_pages.read_text(encoding="utf-8"))

    return extract_pages(path)


def search_pages(pages: list[str], query: str) -> dict:
    term = " ".join(query.split())
    if not term:
        raise HTTPException(status_code=422, detail="Saisis un mot-clé.")

    pattern = re.compile(re.escape(term), re.IGNORECASE)
    results = []
    total = 0

    for number, page in enumerate(pages, start=1):
        text = " ".join(page.split())
        match = pattern.search(text)
        if not match:
            continue

        total += 1
        if len(results) == SEARCH_RESULT_LIMIT:
            continue

        start = max(0, match.start() - 45)
        stop = min(len(text), match.end() + 75)
        excerpt = text[start:stop]
        if start:
            excerpt = "…" + excerpt
        if stop < len(text):
            excerpt += "…"
        results.append({"page": number, "excerpt": excerpt})

    return {"total": total, "results": results}


def pdf_response(path: Path, filename: str) -> FileResponse:
    return FileResponse(
        path,
        media_type="application/pdf",
        filename=filename,
        content_disposition_type="inline",
        headers={"Cache-Control": "no-cache"},
    )


@app.head("/document", include_in_schema=False)
@app.get("/document", response_class=FileResponse)
def get_document() -> FileResponse:
    path = manual_pdf()
    return pdf_response(path, path.name)


@app.get("/document/pages/{page_number}")
def get_manual_page(page_number: int) -> dict[str, int | str]:
    path = manual_pdf()
    return page_response(path, extract_pages(path), page_number)


@app.get("/document/search")
def search_manual(q: str = Query(min_length=1, max_length=160)) -> dict:
    return search_pages(extract_pages(manual_pdf()), q)


@app.post("/documents", status_code=201)
async def upload_document(request: Request) -> dict[str, int | str]:
    content_type = request.headers.get("content-type", "").partition(";")[0].strip().lower()
    if content_type != "application/pdf":
        raise HTTPException(status_code=415, detail="Choisis un fichier PDF.")

    content_length = request.headers.get("content-length", "")
    if content_length.isdecimal() and int(content_length) > MAX_PDF_SIZE:
        raise HTTPException(status_code=413, detail="Le PDF dépasse 50 Mo.")

    document_id = uuid4()
    size = 0
    header = bytearray()
    UPLOAD_DIRECTORY.mkdir(exist_ok=True)

    with TemporaryDirectory(dir=UPLOAD_DIRECTORY) as temporary:
        staged = Path(temporary) / "upload"
        staged.mkdir()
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
        staged.rename(UPLOAD_DIRECTORY / document_id.hex)

    return {"id": str(document_id), "page_count": len(pages)}


@app.head("/documents/{document_id}", include_in_schema=False)
@app.get("/documents/{document_id}", response_class=FileResponse)
def get_uploaded_document(document_id: UUID) -> FileResponse:
    return pdf_response(uploaded_pdf(document_id), "document.pdf")


@app.get("/documents/{document_id}/pages/{page_number}")
def get_uploaded_page(document_id: UUID, page_number: int) -> dict[str, int | str]:
    path = uploaded_pdf(document_id)
    return page_response(path, uploaded_pages(path, document_id), page_number)


@app.get("/documents/{document_id}/search")
def search_uploaded_document(document_id: UUID, q: str = Query(min_length=1, max_length=160)) -> dict:
    path = uploaded_pdf(document_id)
    return search_pages(uploaded_pages(path, document_id), q)
