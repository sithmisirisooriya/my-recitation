"""The core logic: upload notes, ask questions. Knows nothing about the web.

Keeping this separate from main.py means the same logic could sit behind a
website, a command-line tool or a Discord bot, and it's easy to test.
"""

from dataclasses import dataclass

from .ingest import Chunk, chunk_document
from .llm import AnswerWriter, default_writer
from .retrieve import NotesIndex

NOT_FOUND = "I couldn't find anything about that in your notes. Try different wording, or upload the notes that cover it."


class EmptyDocumentError(ValueError):
    """The file had no readable text (for example, a scanned PDF with no text layer)."""


@dataclass
class Answer:
    text: str
    sources: list[Chunk]


class StudyHelper:
    def __init__(self, writer: AnswerWriter | None = None, index: NotesIndex | None = None) -> None:
        self.writer = writer or default_writer()
        self.index = index or NotesIndex()

    def add_notes(self, filename: str, data: bytes) -> int:
        chunks = chunk_document(filename, data)
        if not chunks:
            raise EmptyDocumentError(f"No readable text found in {filename}. If it's a scan, it needs OCR first.")
        self.index.remove_document(filename)  # re-uploading a file replaces the old version
        self.index.add(chunks)
        return len(chunks)

    def remove_notes(self, filename: str) -> bool:
        return self.index.remove_document(filename) > 0

    def documents(self) -> dict[str, int]:
        return self.index.documents()

    def ask(self, question: str) -> Answer:
        matches = self.index.search(question)
        if not matches:
            # Nothing relevant: answer directly instead of paying for an AI call
            # that could only guess.
            return Answer(text=NOT_FOUND, sources=[])
        sources = [chunk for chunk, _score in matches]
        return Answer(text=self.writer.answer(question, sources), sources=sources)
