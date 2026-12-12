from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse

app = FastAPI(title="MaintiDoc")
MANUAL_PATH = Path(__file__).resolve().parents[1] / "doc.pdf"


@app.head("/document", include_in_schema=False)
@app.get("/document", response_class=FileResponse)
def get_document() -> FileResponse:
    if not MANUAL_PATH.is_file():
        raise HTTPException(status_code=404, detail="Le fichier doc.pdf est introuvable.")

    return FileResponse(
        MANUAL_PATH,
        media_type="application/pdf",
        filename=MANUAL_PATH.name,
        content_disposition_type="inline",
        headers={"Cache-Control": "no-cache"},
    )
