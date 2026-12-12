from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import UUID, uuid4

from anyio import open_file
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse

app = FastAPI(title="MaintiDoc")
BACKEND_DIRECTORY = Path(__file__).resolve().parent
MANUAL_PATH = BACKEND_DIRECTORY.parent / "doc.pdf"
UPLOAD_DIRECTORY = BACKEND_DIRECTORY / "uploads"
MAX_PDF_SIZE = 50_000_000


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
    if not MANUAL_PATH.is_file():
        raise HTTPException(status_code=404, detail="Le fichier doc.pdf est introuvable.")

    return pdf_response(MANUAL_PATH, MANUAL_PATH.name)


@app.post("/documents", status_code=201)
async def upload_document(request: Request) -> dict[str, str]:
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
        staged = Path(temporary) / "document.pdf"
        async with await open_file(staged, "wb") as file:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_PDF_SIZE:
                    raise HTTPException(status_code=413, detail="Le PDF dépasse 50 Mo.")
                if len(header) < 1024:
                    header.extend(chunk[: 1024 - len(header)])
                await file.write(chunk)

        if b"%PDF-" not in header:
            raise HTTPException(status_code=415, detail="Le fichier n’est pas un PDF valide.")

        staged.rename(UPLOAD_DIRECTORY / f"{document_id.hex}.pdf")

    return {"id": str(document_id)}


@app.head("/documents/{document_id}", include_in_schema=False)
@app.get("/documents/{document_id}", response_class=FileResponse)
def get_uploaded_document(document_id: UUID) -> FileResponse:
    path = UPLOAD_DIRECTORY / f"{document_id.hex}.pdf"
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Ce PDF est introuvable.")

    return pdf_response(path, "document.pdf")
