"""Saving everything in a small SQLite database (one file on disk).

Tables:
  classes    one row per class (name, exam date)
  documents  uploaded files, each belonging to a class, with a kind:
             lecture, textbook or notes
  chunks     the ~200-word pieces of each document
  concepts   the key ideas found in each lecture, plus what the app
             remembers about how well you know each one
  reviews    a log of every time you studied or were quizzed on a concept
"""

import json
import sqlite3
import threading
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS classes (
    id        INTEGER PRIMARY KEY,
    name      TEXT NOT NULL UNIQUE,
    exam_date TEXT
);
CREATE TABLE IF NOT EXISTS documents (
    id       INTEGER PRIMARY KEY,
    class_id INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    name     TEXT NOT NULL,
    kind     TEXT NOT NULL,
    UNIQUE (class_id, name)
);
CREATE TABLE IF NOT EXISTS chunks (
    id          INTEGER PRIMARY KEY,
    doc_id      INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page        INTEGER,
    text        TEXT NOT NULL,
    is_exercise INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS concepts (
    id            INTEGER PRIMARY KEY,
    class_id      INTEGER NOT NULL REFERENCES classes(id) ON DELETE CASCADE,
    doc_id        INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    position      INTEGER NOT NULL,
    name          TEXT NOT NULL,
    summary       TEXT,
    chunk_ids     TEXT NOT NULL,          -- JSON list of chunk ids that explain it
    interval      REAL,                   -- days until recall drops to 90%; NULL = not learned yet
    last_reviewed TEXT,
    learned_on    TEXT,                   -- the day you first studied it
    reviews       INTEGER NOT NULL DEFAULT 0,
    lapses        INTEGER NOT NULL DEFAULT 0,
    lesson        TEXT                    -- cached lesson JSON, so it's only generated once
);
CREATE TABLE IF NOT EXISTS reviews (
    id         INTEGER PRIMARY KEY,
    concept_id INTEGER NOT NULL REFERENCES concepts(id) ON DELETE CASCADE,
    day        TEXT NOT NULL,
    result     TEXT NOT NULL
);
"""


class Database:
    def __init__(self, path: str | Path = ":memory:") -> None:
        if path != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()  # FastAPI can handle requests on several threads

    def query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def one(self, sql: str, params: tuple = ()) -> dict | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    def run(self, sql: str, params: tuple = ()) -> int:
        """Run an INSERT/UPDATE/DELETE and return the new row's id."""
        with self.lock, self.conn:
            return self.conn.execute(sql, params).lastrowid

    def run_many(self, sql: str, rows: list[tuple]) -> None:
        with self.lock, self.conn:
            self.conn.executemany(sql, rows)


def dumps(value) -> str:
    return json.dumps(value)


def loads(text: str | None, default=None):
    return json.loads(text) if text else default
