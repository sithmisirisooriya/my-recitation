"""Turning uploaded files into small, searchable pieces of text ("chunks").

Why chunks? An AI model can only read so much at once, and a whole semester of
notes is too long. So we cut each document into overlapping pieces of about
200 words and later use only the few pieces that matter.
"""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}
KINDS = ("lecture", "textbook", "notes")


class UnsupportedFileError(ValueError):
    """Raised when someone uploads a file type we can't read."""


@dataclass(frozen=True)
class Chunk:
    id: int
    doc_id: int
    doc_name: str
    kind: str            # lecture, textbook or notes
    page: int | None     # page number for PDFs, None for plain text
    text: str
    is_exercise: bool    # does this piece look like practice problems?


def extract_pages(filename: str, data: bytes) -> list[tuple[int | None, str]]:
    """Return (page_number, text) pairs for a file."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        return [(i + 1, page.extract_text() or "") for i, page in enumerate(reader.pages)]
    if suffix in {".txt", ".md"}:
        return [(None, data.decode("utf-8", errors="replace"))]
    raise UnsupportedFileError(
        f"Can't read '{suffix or filename}' files. Supported: {', '.join(sorted(SUPPORTED_TYPES))}"
    )


def split_text(text: str, max_words: int = 200, overlap: int = 40) -> list[str]:
    """Cut text into pieces of up to `max_words` words.

    Neighbouring pieces share `overlap` words, so a sentence that falls on a
    boundary still appears whole in at least one piece.
    """
    if overlap >= max_words:
        raise ValueError("overlap must be smaller than max_words")
    words = text.split()
    pieces = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        pieces.append(" ".join(words[start:start + max_words]))
        if start + max_words >= len(words):
            break
    return pieces


# Signs that a piece of text is a list of practice problems rather than explanation.
_EXERCISE_HEADING = re.compile(r"\b(exercises?|problems?|homework|practice questions?)\b", re.I)
_TASK_WORDS = re.compile(
    r"\b(find|show that|prove|compute|calculate|evaluate|solve|determine|verify|sketch|what is the probability)\b", re.I
)


def looks_like_exercise(text: str) -> bool:
    tasks = len(_TASK_WORDS.findall(text))
    return tasks >= 3 or (tasks >= 1 and bool(_EXERCISE_HEADING.search(text)))


def chunk_document(filename: str, data: bytes) -> list[tuple[int | None, str, bool]]:
    """Read a file and return (page, text, is_exercise) for each piece."""
    pieces = []
    for page, text in extract_pages(filename, data):
        for piece in split_text(text):
            pieces.append((page, piece, looks_like_exercise(piece)))
    return pieces
