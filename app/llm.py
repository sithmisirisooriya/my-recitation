"""Writing the answer from the matching chunks.

Every answer writer has the same shape: `answer(question, sources) -> str`.
The rest of the app only knows about that shape, so we can swap Claude for
another model, or for the offline writer used in tests, without touching
anything else.
"""

import os
from typing import Protocol

from .ingest import Chunk

SYSTEM_PROMPT = """You are a study helper. Answer the student's question using ONLY the numbered sources from their notes.
- Cite the sources you use with bracketed numbers like [1] or [2][3], right after the claim they support.
- If the sources don't contain the answer, say so plainly. Do not fill gaps from general knowledge.
- Keep it short and clear, like a good tutor. Write math in LaTeX ($...$)."""


class AnswerWriter(Protocol):
    def answer(self, question: str, sources: list[Chunk]) -> str: ...


def format_sources(sources: list[Chunk]) -> str:
    lines = []
    for n, chunk in enumerate(sources, start=1):
        where = f"{chunk.doc_name}, page {chunk.page}" if chunk.page else chunk.doc_name
        lines.append(f"[{n}] ({where})\n{chunk.text}")
    return "\n\n".join(lines)


class ClaudeWriter:
    """Asks Claude (Anthropic's API) to write the answer."""

    def __init__(self, model: str | None = None) -> None:
        import anthropic  # imported here so the app can start without it in offline mode

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the environment
        self.model = model or os.environ.get("STUDY_HELPER_MODEL", "claude-haiku-5-5")

    def answer(self, question: str, sources: list[Chunk]) -> str:
        response = self.client.messages.create(
            model=self.model,
            max_tokens=800,
            system=SYSTEM_PROMPT,
            messages=[{
                "role": "user",
                "content": f"Sources from my notes:\n\n{format_sources(sources)}\n\nQuestion: {question}",
            }],
        )
        return "".join(block.text for block in response.content if block.type == "text")


class OfflineWriter:
    """No AI: just points to the best-matching passage.

    Used when there's no API key, and in tests, so the app always runs.
    """

    def answer(self, question: str, sources: list[Chunk]) -> str:
        preview = " ".join(sources[0].text.split()[:60])
        return f"(Offline mode, no AI model connected.) The most relevant passage is [1]: \"{preview}...\""


def default_writer() -> AnswerWriter:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ClaudeWriter()
    return OfflineWriter()
