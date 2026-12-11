"""The web layer: turns HTTP requests into calls on StudyHelper.

Run with:  uvicorn app.main:app --reload
Then open http://localhost:8000
"""

from pathlib import Path

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from .ingest import UnsupportedFileError
from .service import EmptyDocumentError, StudyHelper

MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
STATIC_DIR = Path(__file__).parent / "static"


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=1000)


def create_app(helper: StudyHelper | None = None) -> FastAPI:
    helper = helper or StudyHelper()
    app = FastAPI(title="My Recitation")

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/documents")
    def list_documents():
        return [{"name": name, "chunks": n} for name, n in helper.documents().items()]

    @app.post("/api/documents", status_code=201)
    async def upload(file: UploadFile):
        data = await file.read()
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(413, "File is too large (limit 20 MB).")
        try:
            n = helper.add_notes(file.filename or "untitled.txt", data)
        except (UnsupportedFileError, EmptyDocumentError) as e:
            raise HTTPException(400, str(e))
        return {"name": file.filename, "chunks": n}

    @app.delete("/api/documents/{name}")
    def delete_document(name: str):
        if not helper.remove_notes(name):
            raise HTTPException(404, f"No document called {name}.")
        return {"deleted": name}

    @app.post("/api/ask")
    def ask(body: Question):
        try:
            result = helper.ask(body.question)
        except Exception as e:  # the AI service being down shouldn't crash the app
            raise HTTPException(502, f"The AI service didn't respond properly: {type(e).__name__}")
        return {
            "answer": result.text,
            "sources": [
                {"n": i, "doc": c.doc_name, "page": c.page, "text": c.text}
                for i, c in enumerate(result.sources, start=1)
            ],
        }

    return app


app = create_app()
