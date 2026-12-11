"""Turning uploaded files into small, searchable pieces of text ("chunks").

Why chunks? An AI model can only read so much at once, and a whole semester of
notes is too long. So we cut each document into overlapping pieces of about
200 words and later send only the few pieces that match the question.
"""

from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from pypdf import PdfReader

SUPPORTED_TYPES = {".pdf", ".txt", ".md"}


class UnsupportedFileError(ValueError):
    """Raised when someone uploads a file type we can't read."""


@dataclass(frozen=True)
class Chunk:
    id: str             # unique, e.g. "lecture3.pdf#p2-1"
    doc_name: str       # which file it came from
    page: int | None    # page number for PDFs, None for plain text
    text: str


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


def chunk_document(filename: str, data: bytes) -> list[Chunk]:
    """Read a file and return all of its chunks, labelled with page numbers."""
    chunks = []
    for page, text in extract_pages(filename, data):
        for i, piece in enumerate(split_text(text)):
            label = f"p{page}-{i}" if page is not None else str(i)
            chunks.append(Chunk(id=f"{filename}#{label}", doc_name=filename, page=page, text=piece))
    return chunks
