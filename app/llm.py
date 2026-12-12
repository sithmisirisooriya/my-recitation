"""Everything the AI model writes: answers, concepts, quizzes, lessons, cheat sheets.

The rest of the app only talks to the `Writer` interface below, so the model
is swappable: ClaudeWriter uses Anthropic's API, and OfflineWriter does a
simple version of every task without AI, so the app (and its tests) always run.

Every task gets numbered passages from your notes, and the model must say
which passage each part came from, so everything can be traced back to a page.
"""

import json
import os
import random
import re
from typing import Protocol

from .ingest import Chunk


class Writer(Protocol):
    def answer(self, question: str, sources: list[Chunk]) -> str: ...
    def concepts(self, doc_name: str, sources: list[Chunk]) -> list[dict]: ...
    def quiz(self, concepts: list[tuple[str, list[Chunk]]], sources: list[Chunk]) -> list[dict]: ...
    def lesson(self, concept: str, sources: list[Chunk]) -> dict: ...
    def cheat_sheet(self, title: str, topics: list[str], sources: list[Chunk]) -> str: ...


def number_sources(sources: list[Chunk]) -> str:
    lines = []
    for n, c in enumerate(sources, start=1):
        where = f"{c.doc_name}, page {c.page}" if c.page else c.doc_name
        lines.append(f"[{n}] ({where})\n{c.text}")
    return "\n\n".join(lines)


def parse_json(text: str):
    """Pull the JSON out of a model reply, even if it added words around it."""
    match = re.search(r"(\[.*\]|\{.*\})", text, re.S)
    if not match:
        raise ValueError("The model didn't return JSON.")
    return json.loads(match.group(1))


def clean_quiz(items: list[dict], n_concepts: int, n_sources: int) -> list[dict]:
    """Keep only well-formed questions, so one bad item can't break the quiz."""
    good = []
    for q in items if isinstance(items, list) else []:
        try:
            options = [str(o) for o in q["options"]]
            answer, concept = int(q["answer"]), int(q["concept"])
        except (KeyError, TypeError, ValueError):
            continue
        if len(options) >= 2 and 0 <= answer < len(options) and 1 <= concept <= n_concepts:
            source = q.get("source")
            good.append({
                "concept": concept,
                "question": str(q.get("question", "")),
                "options": options,
                "answer": answer,
                "explanation": str(q.get("explanation", "")),
                "source": source if isinstance(source, int) and 1 <= source <= n_sources else None,
            })
    return good


GROUNDING = (
    "Use ONLY the numbered sources from the student's notes. Cite them with bracketed numbers like [1] or [2][3] "
    "right after the claim they support. If the sources don't cover something, say so instead of guessing. "
    "Write math in LaTeX: $...$ inline, $$...$$ for display."
)


class ClaudeWriter:
    """Uses Claude (Anthropic's API). Reads ANTHROPIC_API_KEY from the environment."""

    def __init__(self, model: str | None = None) -> None:
        import anthropic  # imported here so offline mode works without it

        self.client = anthropic.Anthropic()
        self.model = model or os.environ.get("RECITATION_MODEL", "claude-haiku-5-5")

    def _ask(self, system: str, prompt: str, max_tokens: int = 1200) -> str:
        response = self.client.messages.create(
            model=self.model, max_tokens=max_tokens, system=system,
            messages=[{"role": "user", "content": prompt}],
        )
        return "".join(b.text for b in response.content if b.type == "text")

    def answer(self, question, sources):
        system = "You are a patient tutor answering a student's question about their course. " + GROUNDING
        return self._ask(system, f"Sources:\n\n{number_sources(sources)}\n\nQuestion: {question}", 800)

    def concepts(self, doc_name, sources):
        prompt = (
            f"Passages from the lecture '{doc_name}':\n\n{number_sources(sources)}\n\n"
            "List the key concepts a student must learn from this lecture, in the order they appear, "
            "between 3 and 10 of them. Return ONLY a JSON array like "
            '[{"name": "Bayes\' rule", "summary": "one sentence", "sources": [2, 3]}]'
        )
        items = parse_json(self._ask("You organize course material into concepts.", prompt, 1500))
        return [i for i in items if isinstance(i, dict) and i.get("name")]

    def quiz(self, concepts, sources):
        listing = "\n".join(f"Concept {k}: {name}" for k, (name, _) in enumerate(concepts, start=1))
        prompt = (
            f"Sources:\n\n{number_sources(sources)}\n\n{listing}\n\n"
            "Write one multiple-choice question for each concept, testing understanding rather than memorized wording. "
            "Each has 4 options with exactly one correct. Base every question on the sources. Return ONLY a JSON array like "
            '[{"concept": 1, "question": "...", "options": ["...", "...", "...", "..."], "answer": 0, '
            '"explanation": "why the answer is right, citing [n]", "source": 2}]'
        )
        items = parse_json(self._ask("You write quiz questions for students. " + GROUNDING, prompt, 2500))
        return clean_quiz(items, len(concepts), len(sources))

    def lesson(self, concept, sources):
        prompt = (
            f"Sources:\n\n{number_sources(sources)}\n\n"
            f"Teach the concept '{concept}' like a tutor in a short study session: a clear explanation "
            "(2 to 4 short paragraphs), then 2 example problems with step-by-step solutions, in the style of the course. "
            'Return ONLY JSON: {"explanation": "...", "examples": [{"question": "...", "solution": "..."}]}'
        )
        data = parse_json(self._ask("You are a tutor. " + GROUNDING, prompt, 2500))
        return {"explanation": str(data.get("explanation", "")), "examples": list(data.get("examples", []))[:3]}

    def cheat_sheet(self, title, topics, sources):
        focus = f"Focus on: {', '.join(topics)}." if topics else "Cover the most important material."
        prompt = (
            f"Sources:\n\n{number_sources(sources)}\n\n"
            f"Make a one-page exam cheat sheet for {title}. {focus} Use Markdown: '## ' section headings, "
            "short bullet points, **bold** key terms, and every key definition and formula. Cite sources as [n]."
        )
        return self._ask("You make dense, accurate study sheets. " + GROUNDING, prompt, 3000)


# ---------------------------------------------------------------------------

STOPWORDS = set(
    "about above after again against because before being below between could during every first from have having "
    "other their there these those through under until which while would where when what whose shall should".split()
)


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.split()) >= 6]


def _key_words(text: str) -> list[str]:
    words = re.findall(r"[A-Za-z][A-Za-z\-]{4,}", text)
    return [w for w in words if w.lower() not in STOPWORDS]


class OfflineWriter:
    """No AI: simple, predictable versions of every task, built from the notes themselves."""

    def answer(self, question, sources):
        preview = " ".join(sources[0].text.split()[:60])
        return f"(Offline mode, no AI model connected.) The most relevant passage is [1]: \"{preview}...\""

    def concepts(self, doc_name, sources):
        # One concept per page (or per few chunks for plain text), named by its opening words.
        groups: dict = {}
        for n, c in enumerate(sources, start=1):
            groups.setdefault(c.page if c.page is not None else (n - 1) // 3, []).append(n)
        out = []
        for numbers in list(groups.values())[:10]:
            words = sources[numbers[0] - 1].text.split()
            out.append({"name": " ".join(words[:6]), "summary": " ".join(words[:25]), "sources": numbers})
        return out

    def quiz(self, concepts, sources):
        # Fill-in-the-blank: hide an important word from a sentence of the notes.
        rng = random.Random(0)
        pool = sorted({w for c in sources for w in _key_words(c.text)})
        questions = []
        for k, (_name, chunks) in enumerate(concepts, start=1):
            sentence = next((s for c in chunks for s in _sentences(c.text) if _key_words(s)), None)
            if not sentence:
                continue
            word = max(_key_words(sentence), key=len)
            wrong = [w for w in pool if w.lower() != word.lower()]
            options = rng.sample(wrong, min(3, len(wrong))) + [word]
            rng.shuffle(options)
            source = sources.index(chunks[0]) + 1
            questions.append({
                "concept": k,
                "question": "Fill in the blank: " + re.sub(rf"\b{re.escape(word)}\b", "_____", sentence, count=1),
                "options": options,
                "answer": options.index(word),
                "explanation": f"From your notes [{source}]: \"{sentence}\"",
                "source": source,
            })
        return questions

    def lesson(self, concept, sources):
        text = "\n\n".join(f"{c.text} [{n}]" for n, c in enumerate(sources[:2], start=1))
        return {"explanation": f"(Offline mode.) Here's what your notes say about {concept}:\n\n{text}", "examples": []}

    def cheat_sheet(self, title, topics, sources):
        lines = [f"## {title}"]
        for n, c in enumerate(sources, start=1):
            first = (_sentences(c.text) or [" ".join(c.text.split()[:30])])[0]
            lines.append(f"- {first} [{n}]")
        return "(Offline mode: key sentences from your notes.)\n\n" + "\n".join(lines)


def default_writer() -> Writer:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return ClaudeWriter()
    return OfflineWriter()
