"""The web layer: turns HTTP requests into calls on Recitation (service.py).

Run with:  uvicorn app.main:app --reload
Then open http://localhost:8000
"""

import os
import shutil
import tempfile
from datetime import date
from pathlib import Path

from fastapi import FastAPI, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from .db import Database
from .ingest import UnsupportedFileError, check_supported
from .memory import RESULTS
from .service import EmptyDocumentError, NotFoundError, Recitation

MAX_UPLOAD_BYTES = 100 * 1024 * 1024  # 100 MB, big enough for most textbooks
STATIC_DIR = Path(__file__).parent / "static"


class NewClass(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class ExamDate(BaseModel):
    exam_date: date | None = None


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    kinds: list[str] | None = None


class QuizRequest(BaseModel):
    mode: str = Field("due", pattern="^(due|docs|class)$")
    doc_ids: list[int] = []
    n: int = Field(5, ge=1, le=10)


class ReviewResult(BaseModel):
    result: str = Field(pattern="^(" + "|".join(RESULTS) + ")$")


class SheetRequest(BaseModel):
    doc_ids: list[int] = []
    topics: list[str] = []


class SimilarRequest(BaseModel):
    text: str = Field(min_length=1, max_length=4000)
    kinds: list[str] = ["textbook", "lecture", "notes"]
    exercises_only: bool = True


def create_app(app_core: Recitation | None = None) -> FastAPI:
    core = app_core or Recitation(Database(os.environ.get("RECITATION_DB", "data/recitation.db")))
    app = FastAPI(title="My Recitation")

    # Turn the core's errors into clear HTTP responses in one place.
    @app.exception_handler(NotFoundError)
    async def not_found(_, e):
        return JSONResponse({"detail": str(e)}, status_code=404)

    @app.exception_handler(ValueError)
    async def bad_input(_, e):
        return JSONResponse({"detail": str(e)}, status_code=400)

    def ai_call(fn, *args, **kwargs):
        """Run something that calls the AI model; if the AI service fails, say so instead of crashing."""
        try:
            return fn(*args, **kwargs)
        except (NotFoundError, ValueError):
            raise
        except Exception as e:
            raise HTTPException(502, f"The AI service didn't respond properly ({type(e).__name__}). Try again.")

    @app.get("/")
    def home():
        return FileResponse(STATIC_DIR / "index.html")

    # ---- classes
    @app.get("/api/classes")
    def list_classes():
        return core.list_classes()

    @app.post("/api/classes", status_code=201)
    def create_class(body: NewClass):
        return core.create_class(body.name)

    @app.put("/api/classes/{class_id}/exam")
    def set_exam(class_id: int, body: ExamDate):
        core.set_exam(class_id, body.exam_date)
        return {"exam_date": body.exam_date}

    @app.delete("/api/classes/{class_id}")
    def delete_class(class_id: int):
        core.delete_class(class_id)
        return {"deleted": class_id}

    # ---- documents
    @app.get("/api/classes/{class_id}/documents")
    def documents(class_id: int):
        return core.documents(class_id)

    @app.post("/api/classes/{class_id}/documents", status_code=201)
    def upload(class_id: int, file: UploadFile, kind: str = Form("lecture")):
        name = file.filename or "untitled.txt"
        try:
            check_supported(name)
        except UnsupportedFileError as e:
            raise HTTPException(400, str(e))
        # Copy the upload to a temporary file in 1 MB pieces, so a big textbook
        # never sits in memory all at once. It's deleted as soon as it's read.
        with tempfile.NamedTemporaryFile(suffix=Path(name).suffix) as tmp:
            shutil.copyfileobj(file.file, tmp, length=1024 * 1024)
            tmp.flush()
            if tmp.tell() > MAX_UPLOAD_BYTES:
                raise HTTPException(413, "File is too large (limit 100 MB).")
            try:
                return core.add_document(class_id, name, Path(tmp.name), kind)
            except (UnsupportedFileError, EmptyDocumentError) as e:
                raise HTTPException(400, str(e))

    @app.delete("/api/documents/{doc_id}")
    def delete_document(doc_id: int):
        core.remove_document(doc_id)
        return {"deleted": doc_id}

    # ---- studying
    @app.post("/api/classes/{class_id}/ask")
    def ask(class_id: int, body: Question):
        return ai_call(core.ask, class_id, body.question, body.kinds)

    @app.get("/api/classes/{class_id}/today")
    def today(class_id: int):
        return core.today_session(class_id)

    @app.get("/api/classes/{class_id}/plan")
    def plan(class_id: int):
        return core.plan(class_id)

    @app.get("/api/classes/{class_id}/review")
    def review(class_id: int):
        return core.review(class_id)

    @app.get("/api/concepts/{concept_id}/lesson")
    def lesson(concept_id: int):
        return ai_call(core.lesson, concept_id)

    @app.post("/api/concepts/{concept_id}/learned")
    def learned(concept_id: int):
        return core.mark_learned(concept_id)

    @app.post("/api/concepts/{concept_id}/review")
    def record_review(concept_id: int, body: ReviewResult):
        return core.record_review(concept_id, body.result)

    @app.post("/api/classes/{class_id}/quiz")
    def quiz(class_id: int, body: QuizRequest):
        return ai_call(core.make_quiz, class_id, body.mode, body.doc_ids, body.n)

    @app.post("/api/classes/{class_id}/cheatsheet")
    def cheat_sheet(class_id: int, body: SheetRequest):
        return ai_call(core.cheat_sheet, class_id, body.doc_ids, body.topics)

    @app.post("/api/classes/{class_id}/similar")
    def similar(class_id: int, body: SimilarRequest):
        return core.similar(class_id, body.text, body.kinds, body.exercises_only)

    return app


app = create_app()
