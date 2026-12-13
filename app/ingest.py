"""Turning uploaded files into small, searchable pieces of text ("chunks").

Why chunks? An AI model can only read so much at once, and a whole semester of
notes is too long. So we cut each document into overlapping pieces of about
200 words and later use only the few pieces that matter.
"""

import re
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Union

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


Source = Union[bytes, Path]   # the file's contents, or where it's saved on disk


def extract_pages(filename: str, source: Source):
    """Yield (page_number, text) pairs for a file, one page at a time.

    Reading from a path on disk (instead of bytes in memory) matters for big
    textbooks: the PDF reader then only loads each page as it needs it, rather
    than holding the whole file, images and all, in memory.
    """
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        # Pass an open file, not a path: given a path, pypdf reads the whole file into memory.
        with (open(source, "rb") if isinstance(source, Path) else BytesIO(source)) as fh:
            reader = PdfReader(fh)
            for i in range(len(reader.pages)):
                yield i + 1, reader.pages[i].extract_text() or ""
                if i % 20 == 19:
                    # pypdf keeps every object it has read (images included); drop them as we go.
                    getattr(reader, "resolved_objects", {}).clear()
        return
    if suffix in {".txt", ".md"}:
        data = source.read_bytes() if isinstance(source, Path) else source
        yield None, data.decode("utf-8", errors="replace")
        return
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


def check_supported(filename: str) -> None:
    if Path(filename).suffix.lower() not in SUPPORTED_TYPES:
        raise UnsupportedFileError(
            f"Can't read '{Path(filename).suffix or filename}' files. Supported: {', '.join(sorted(SUPPORTED_TYPES))}"
        )


def chunk_document(filename: str, source: Source) -> list[tuple[int | None, str, bool]]:
    """Read a file and return (page, text, is_exercise) for each piece."""
    check_supported(filename)
    pieces = []
    for page, text in extract_pages(filename, source):
        for piece in split_text(text):
            pieces.append((page, piece, looks_like_exercise(piece)))
    return pieces
