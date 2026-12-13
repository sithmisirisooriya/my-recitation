"""The core logic of My Recitation. Knows nothing about the web.

It connects the pieces: the database (db.py), search (retrieve.py), the AI
writer (llm.py), the forgetting model (memory.py) and the planner (planner.py).
Keeping this separate from main.py means the same logic could sit behind a
website, a phone app or a chat bot, and it's easy to test.
"""

import random
from collections import OrderedDict
from datetime import date
from typing import Callable

from . import memory, planner
from .db import Database, dumps, loads
from .ingest import KINDS, Chunk, Source, chunk_document
from .llm import OfflineWriter, Writer, default_writer
from .retrieve import ClassIndex

NOT_FOUND = "I couldn't find anything about that in your notes. Try different wording, or upload the notes that cover it."
CONCEPT_SAMPLE = 30      # most chunks of one lecture used to find its concepts
SHEET_SOURCES = 24       # most chunks used for one cheat sheet
MAX_QUIZ = 10
CACHED_INDEXES = 2       # search indexes kept in memory; others are rebuilt when needed


class NotFoundError(LookupError):
    pass


class EmptyDocumentError(ValueError):
    """The file had no readable text (for example, a scanned PDF with no text layer)."""


def evenly_spaced(items: list, k: int) -> list:
    if len(items) <= k:
        return items
    step = len(items) / k
    return [items[int(i * step)] for i in range(k)]


def parse_day(text: str | None) -> date | None:
    return date.fromisoformat(text) if text else None


class Recitation:
    def __init__(self, db: Database | None = None, writer: Writer | None = None,
                 today: Callable[[], date] = date.today) -> None:
        self.db = db or Database()
        self.writer = writer or default_writer()
        self.today = today
        self._indexes: OrderedDict[int, ClassIndex] = OrderedDict()

    # ------------------------------------------------------------------ classes

    def list_classes(self) -> list[dict]:
        """Every class with a summary for its card on the home page."""
        rows = self.db.query(
            "SELECT c.id, c.name, c.exam_date, COUNT(d.id) AS documents FROM classes c "
            "LEFT JOIN documents d ON d.class_id = c.id GROUP BY c.id ORDER BY c.id"
        )
        for row in rows:
            concepts = self.concepts(row["id"])
            exam = self._exam(row["id"])
            row.update(
                concepts=len(concepts),
                studied=sum(c["started"] for c in concepts),
                due=sum(c["due"] for c in concepts),
                exam_date=exam.isoformat() if exam else None,
                days_to_exam=(exam - self.today()).days if exam else None,
            )
        return rows

    def create_class(self, name: str) -> dict:
        name = name.strip()
        if not name:
            raise ValueError("Give the class a name.")
        if self.db.one("SELECT id FROM classes WHERE name = ?", (name,)):
            raise ValueError(f"You already have a class called {name}.")
        class_id = self.db.run("INSERT INTO classes (name) VALUES (?)", (name,))
        return {"id": class_id, "name": name, "exam_date": None, "documents": 0,
                "concepts": 0, "studied": 0, "due": 0, "days_to_exam": None}

    def set_exam(self, class_id: int, exam: date | None) -> None:
        self._class(class_id)
        if exam is not None and exam <= self.today():
            raise ValueError("Pick an exam date after today.")
        self.db.run("UPDATE classes SET exam_date = ? WHERE id = ?", (exam.isoformat() if exam else None, class_id))

    def delete_class(self, class_id: int) -> None:
        self._class(class_id)
        self.db.run("DELETE FROM classes WHERE id = ?", (class_id,))
        self._indexes.pop(class_id, None)

    def _class(self, class_id: int) -> dict:
        row = self.db.one("SELECT * FROM classes WHERE id = ?", (class_id,))
        if row is None:
            raise NotFoundError("That class doesn't exist.")
        return row

    def _exam(self, class_id: int) -> date | None:
        exam = parse_day(self._class(class_id)["exam_date"])
        return exam if exam and exam > self.today() else None

    # ---------------------------------------------------------------- documents

    def add_document(self, class_id: int, filename: str, data: Source, kind: str) -> dict:
        self._class(class_id)
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {', '.join(KINDS)}")
        pieces = chunk_document(filename, data)
        if not pieces:
            raise EmptyDocumentError(f"No readable text found in {filename}. If it's a scan, it needs OCR first.")

        # Uploading a file with the same name replaces the old one.
        self.db.run("DELETE FROM documents WHERE class_id = ? AND name = ?", (class_id, filename))
        doc_id = self.db.run("INSERT INTO documents (class_id, name, kind) VALUES (?, ?, ?)", (class_id, filename, kind))
        self.db.run_many(
            "INSERT INTO chunks (doc_id, page, text, is_exercise) VALUES (?, ?, ?, ?)",
            [(doc_id, page, text, int(ex)) for page, text, ex in pieces],
        )
        self._indexes.pop(class_id, None)

        # Textbooks are used as a reference (answers and practice problems), so
        # only lectures and notes are broken into concepts to study.
        concepts = self._extract_concepts(class_id, doc_id, filename) if kind != "textbook" else 0
        return {"id": doc_id, "name": filename, "kind": kind, "chunks": len(pieces), "concepts": concepts}

    def _extract_concepts(self, class_id: int, doc_id: int, doc_name: str) -> int:
        sample = evenly_spaced(self._chunks(doc_id=doc_id), CONCEPT_SAMPLE)
        try:
            items = self.writer.concepts(doc_name, sample)
        except Exception:
            items = []
        if not items:  # the AI failed or found nothing: fall back to one concept per page
            items = OfflineWriter().concepts(doc_name, sample)
        rows = []
        for position, item in enumerate(items):
            numbers = [n for n in item.get("sources", []) if isinstance(n, int) and 1 <= n <= len(sample)]
            chunk_ids = [sample[n - 1].id for n in numbers] or [sample[min(position, len(sample) - 1)].id]
            rows.append((class_id, doc_id, position, str(item["name"])[:120], str(item.get("summary", "")), dumps(chunk_ids)))
        self.db.run_many(
            "INSERT INTO concepts (class_id, doc_id, position, name, summary, chunk_ids) VALUES (?, ?, ?, ?, ?, ?)", rows
        )
        return len(rows)

    def documents(self, class_id: int) -> list[dict]:
        self._class(class_id)
        return self.db.query(
            "SELECT d.id, d.name, d.kind, "
            "(SELECT COUNT(*) FROM chunks WHERE doc_id = d.id) AS chunks, "
            "(SELECT COUNT(*) FROM concepts WHERE doc_id = d.id) AS concepts "
            "FROM documents d WHERE d.class_id = ? ORDER BY d.id", (class_id,)
        )

    def remove_document(self, doc_id: int) -> None:
        row = self.db.one("SELECT class_id FROM documents WHERE id = ?", (doc_id,))
        if row is None:
            raise NotFoundError("That document doesn't exist.")
        self.db.run("DELETE FROM documents WHERE id = ?", (doc_id,))
        self._indexes.pop(row["class_id"], None)

    def _chunks(self, class_id: int | None = None, doc_id: int | None = None, ids: list[int] | None = None) -> list[Chunk]:
        sql = ("SELECT ch.id, ch.doc_id, d.name AS doc_name, d.kind, ch.page, ch.text, ch.is_exercise "
               "FROM chunks ch JOIN documents d ON d.id = ch.doc_id ")
        if ids is not None:
            if not ids:
                return []
            rows = self.db.query(sql + f"WHERE ch.id IN ({','.join('?' * len(ids))}) ORDER BY ch.id", tuple(ids))
        elif doc_id is not None:
            rows = self.db.query(sql + "WHERE ch.doc_id = ? ORDER BY ch.id", (doc_id,))
        else:
            rows = self.db.query(sql + "WHERE d.class_id = ? ORDER BY ch.id", (class_id,))
        return [Chunk(**{**r, "is_exercise": bool(r["is_exercise"])}) for r in rows]

    def _index(self, class_id: int) -> ClassIndex:
        if class_id in self._indexes:
            self._indexes.move_to_end(class_id)
        else:
            self._indexes[class_id] = ClassIndex(self._chunks(class_id=class_id))
            while len(self._indexes) > CACHED_INDEXES:   # forget the least recently used class
                self._indexes.popitem(last=False)
        return self._indexes[class_id]

    # ---------------------------------------------------------------------- ask

    def ask(self, class_id: int, question: str, kinds: list[str] | None = None) -> dict:
        self._class(class_id)
        where = (lambda c: c.kind in kinds) if kinds else None
        matches = self._index(class_id).search(question, where=where)
        if not matches:
            # Nothing relevant: answer directly instead of paying for an AI call that could only guess.
            return {"answer": NOT_FOUND, "sources": []}
        sources = [c for c, _ in matches]
        return {"answer": self.writer.answer(question, sources), "sources": self._source_list(sources)}

    @staticmethod
    def _source_list(sources: list[Chunk]) -> list[dict]:
        return [{"n": n, "doc": c.doc_name, "kind": c.kind, "page": c.page, "text": c.text}
                for n, c in enumerate(sources, start=1)]

    # ----------------------------------------------------------------- concepts

    def _concept_rows(self, class_id: int) -> list[dict]:
        return self.db.query(
            "SELECT c.*, d.name AS doc_name FROM concepts c JOIN documents d ON d.id = c.doc_id "
            "WHERE c.class_id = ? ORDER BY c.doc_id, c.position", (class_id,)
        )

    def _concept(self, concept_id: int) -> dict:
        row = self.db.one("SELECT c.*, d.name AS doc_name FROM concepts c JOIN documents d ON d.id = c.doc_id "
                          "WHERE c.id = ?", (concept_id,))
        if row is None:
            raise NotFoundError("That concept doesn't exist.")
        return row

    def _view(self, row: dict, exam: date | None) -> dict:
        """A concept plus what the forgetting model says about it today."""
        today = self.today()
        last = parse_day(row["last_reviewed"])
        interval = row["interval"]
        started = interval is not None
        view = {
            "id": row["id"], "name": row["name"], "summary": row["summary"], "doc": row["doc_name"],
            "doc_id": row["doc_id"], "started": started, "reviews": row["reviews"], "lapses": row["lapses"],
            "interval_days": round(interval, 1) if started else None,
            "recall": round(memory.recall(interval, (today - last).days), 3) if started else None,
            "recall_on_exam": round(memory.recall(interval, (exam - last).days), 3) if started and exam else None,
            "due": memory.is_due(interval, last, today, exam),
            "next_review": memory.next_due(last, interval, exam).isoformat() if started else None,
            "learned_today": row["learned_on"] == today.isoformat(),
        }
        if not started:
            view["status"] = "Not studied yet"
        elif view["due"]:
            view["status"] = f"Due now. Predicted recall {view['recall']:.0%}"
        elif row["lapses"]:
            view["status"] = f"Missed {row['lapses']} time{'s' if row['lapses'] > 1 else ''}"
        else:
            view["status"] = "Solid"
        return view

    def concepts(self, class_id: int) -> list[dict]:
        exam = self._exam(class_id)
        return [self._view(r, exam) for r in self._concept_rows(class_id)]

    # ----------------------------------------------------------------- learning

    def lesson(self, concept_id: int) -> dict:
        row = self._concept(concept_id)
        sources = self._chunks(ids=loads(row["chunk_ids"], []))
        lesson = loads(row["lesson"])
        if lesson is None:
            lesson = self.writer.lesson(row["name"], sources)
            if not isinstance(self.writer, OfflineWriter):  # only cache real lessons
                self.db.run("UPDATE concepts SET lesson = ? WHERE id = ?", (dumps(lesson), concept_id))
        practice = self.similar(row["class_id"], f"{row['name']} {row['summary'] or ''}",
                                kinds=["textbook", "lecture", "notes"], exercises_only=True, k=3)
        return {"concept": self._view(row, self._exam(row["class_id"])), **lesson,
                "sources": self._source_list(sources), "practice": practice}

    def mark_learned(self, concept_id: int) -> dict:
        row = self._concept(concept_id)
        if row["interval"] is None:
            today = self.today().isoformat()
            self.db.run(
                "UPDATE concepts SET interval = ?, last_reviewed = ?, learned_on = ?, reviews = reviews + 1 WHERE id = ?",
                (memory.FIRST_INTERVAL, today, today, concept_id),
            )
            self.db.run("INSERT INTO reviews (concept_id, day, result) VALUES (?, ?, 'learned')", (concept_id, today))
        return self._view(self._concept(concept_id), self._exam(row["class_id"]))

    def record_review(self, concept_id: int, result: str) -> dict:
        row = self._concept(concept_id)
        interval, lapses = memory.update(row["interval"], row["lapses"], result)
        today = self.today().isoformat()
        self.db.run(
            "UPDATE concepts SET interval = ?, lapses = ?, last_reviewed = ?, reviews = reviews + 1, "
            "learned_on = COALESCE(learned_on, ?) WHERE id = ?",
            (interval, lapses, today, today, concept_id),
        )
        self.db.run("INSERT INTO reviews (concept_id, day, result) VALUES (?, ?, ?)", (concept_id, today, result))
        return self._view(self._concept(concept_id), self._exam(row["class_id"]))

    # --------------------------------------------------------------------- quiz

    def make_quiz(self, class_id: int, mode: str = "due", doc_ids: list[int] | None = None, n: int = 5) -> dict:
        """mode: "due" (what you're about to forget), "docs" (chosen lectures) or "class" (everything)."""
        exam = self._exam(class_id)
        rows = self._concept_rows(class_id)
        views = {r["id"]: self._view(r, exam) for r in rows}
        if mode == "docs":
            rows = [r for r in rows if r["doc_id"] in set(doc_ids or [])]
        elif mode == "due":
            due = [r for r in rows if views[r["id"]]["due"]]
            # Nothing due: quiz the weakest concepts you've started instead.
            rows = due or [r for r in rows if views[r["id"]]["started"]] or rows
        if not rows:
            return {"questions": [], "message": "No concepts to quiz yet. Upload a lecture first."}

        # Weakest first (not-started counts as weakest), then shuffle the chosen few.
        rows.sort(key=lambda r: views[r["id"]]["recall"] if views[r["id"]]["started"] else -1)
        chosen = rows[: max(1, min(n, MAX_QUIZ))]
        random.shuffle(chosen)

        pairs, sources = [], []
        for r in chosen:
            chunks = self._chunks(ids=loads(r["chunk_ids"], []))[:2]
            pairs.append((r["name"], chunks))
            sources.extend(c for c in chunks if c not in sources)
        questions = self.writer.quiz(pairs, sources)
        for q in questions:
            concept = chosen[q["concept"] - 1]
            q["concept_id"], q["concept_name"] = concept["id"], concept["name"]
            src = sources[q["source"] - 1] if q.get("source") else None
            q["source"] = {"doc": src.doc_name, "page": src.page, "text": src.text} if src else None
        return {"questions": questions, "message": None if questions else "Couldn't write questions from these notes."}

    # ------------------------------------------------------------------- review

    def review(self, class_id: int) -> dict:
        exam = self._exam(class_id)
        items = self.concepts(class_id)
        started = [c for c in items if c["started"]]
        started.sort(key=lambda c: (not c["due"], c["recall"]))
        return {
            "exam": exam.isoformat() if exam else None,
            "due": sum(c["due"] for c in started),
            "studied": len(started),
            "not_started": len(items) - len(started),
            "items": started + [c for c in items if not c["started"]],
        }

    # --------------------------------------------------------------------- plan

    def _planned(self, class_id: int) -> list[planner.PlannedConcept]:
        return [planner.PlannedConcept(r["id"], r["name"], r["interval"], parse_day(r["last_reviewed"]),
                                       r["lapses"], parse_day(r["learned_on"]))
                for r in self._concept_rows(class_id)]

    def plan(self, class_id: int) -> dict:
        exam = self._exam(class_id)
        if exam is None:
            return {"exam": None, "days": []}
        concepts = self._planned(class_id)
        names = {c.id: c.name for c in concepts}
        days = planner.build_plan(concepts, self.today(), exam)
        return {
            "exam": exam.isoformat(),
            "days": [{"date": d.day.isoformat(), "kind": d.kind, "reviews": d.reviews,
                      "new": [{"id": i, "name": names[i]} for i in d.new]} for d in days],
        }

    def today_session(self, class_id: int) -> dict:
        exam = self._exam(class_id)
        today = self.today()
        new_ids = planner.todays_new(self._planned(class_id), today, exam)
        views = {c["id"]: c for c in self.concepts(class_id)}
        return {
            "date": today.isoformat(),
            "exam": exam.isoformat() if exam else None,
            "days_to_exam": (exam - today).days if exam else None,
            "new": [views[i] for i in new_ids],
            "due": [c for c in views.values() if c["due"]],
        }

    # -------------------------------------------------------------- cheat sheet

    def cheat_sheet(self, class_id: int, doc_ids: list[int] | None = None, topics: list[str] | None = None) -> dict:
        """From chosen documents and/or topics, or the whole class if neither is given."""
        cls = self._class(class_id)
        topics = [t.strip() for t in (topics or []) if t.strip()]
        allowed = set(doc_ids or [])
        in_scope = (lambda c: c.doc_id in allowed) if allowed else None

        if topics:
            per_topic = max(2, SHEET_SOURCES // len(topics))
            sources: list[Chunk] = []
            for t in topics:
                for c, _ in self._index(class_id).search(t, k=per_topic, where=in_scope):
                    if c not in sources:
                        sources.append(c)
        else:
            # Use the passages behind each concept, so the sheet covers every idea.
            concept_rows = [r for r in self._concept_rows(class_id) if not allowed or r["doc_id"] in allowed]
            ids = list(dict.fromkeys(i for r in concept_rows for i in loads(r["chunk_ids"], [])))
            sources = self._chunks(ids=ids) if ids else [
                c for c in self._chunks(class_id=class_id) if in_scope is None or in_scope(c)
            ]
            sources = evenly_spaced(sources, SHEET_SOURCES)
        if not sources:
            return {"title": cls["name"], "markdown": NOT_FOUND, "sources": []}

        if allowed:
            names = [d["name"] for d in self.documents(class_id) if d["id"] in allowed]
            title = f"{cls['name']}: {', '.join(names)}"
        else:
            title = cls["name"]
        return {"title": title, "markdown": self.writer.cheat_sheet(title, topics, sources),
                "sources": self._source_list(sources)}

    # --------------------------------------------------------- similar problems

    def similar(self, class_id: int, text: str, kinds: list[str] | None = None,
                exercises_only: bool = True, k: int = 6) -> list[dict]:
        """Which textbook or lecture passages are most like this question?"""
        kinds = kinds or list(KINDS)

        def where(c: Chunk) -> bool:
            return c.kind in kinds and (c.is_exercise or not exercises_only)

        return [{"doc": c.doc_name, "kind": c.kind, "page": c.page, "text": c.text, "score": round(s, 3)}
                for c, s in self._index(class_id).search(text, k=k, min_score=0.02, where=where)]
