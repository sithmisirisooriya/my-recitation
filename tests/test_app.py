"""Tests for My Recitation. They run with the offline writer, so they need no API key or internet."""

import pytest
from fastapi.testclient import TestClient

from app.ingest import UnsupportedFileError, chunk_document, split_text
from app.llm import OfflineWriter
from app.main import create_app
from app.retrieve import NotesIndex
from app.service import NOT_FOUND, StudyHelper

NOTES = b"""
Two events A and B are independent if P(A and B) = P(A) P(B).
Knowing that A happened does not change the probability of B.

Two events are mutually exclusive if they cannot both happen, so P(A and B) = 0.
Mutually exclusive events with positive probability are never independent.

The expected value of a discrete random variable X is the sum of x times P(X = x).
Variance measures spread: Var(X) = E[X^2] - (E[X])^2.
"""


# --- splitting ---------------------------------------------------------------

def test_split_text_overlaps_and_covers_everything():
    words = [f"w{i}" for i in range(450)]
    pieces = split_text(" ".join(words), max_words=200, overlap=40)
    assert len(pieces) == 3
    assert pieces[0].split()[-40:] == pieces[1].split()[:40]   # neighbours share words
    assert pieces[-1].split()[-1] == "w449"                    # nothing lost at the end


def test_split_text_empty():
    assert split_text("   ") == []


def test_unsupported_file_type():
    with pytest.raises(UnsupportedFileError):
        chunk_document("photo.png", b"...")


# --- retrieval ---------------------------------------------------------------

def make_index():
    index = NotesIndex()
    index.add(chunk_document("prob.txt", b"Independent events: P(A and B) = P(A) P(B)."))
    index.add(chunk_document("calc.txt", b"The derivative of sin x is cos x. Integration by parts."))
    return index


def test_search_ranks_the_right_document_first():
    results = make_index().search("are these events independent?")
    assert results[0][0].doc_name == "prob.txt"


def test_search_ignores_unrelated_questions():
    assert make_index().search("recipe for banana bread") == []


def test_remove_document():
    index = make_index()
    index.remove_document("calc.txt")
    assert index.documents() == {"prob.txt": 1}


# --- the whole app through HTTP -----------------------------------------------

@pytest.fixture
def client():
    return TestClient(create_app(StudyHelper(writer=OfflineWriter())))


def test_upload_then_ask(client):
    r = client.post("/api/documents", files={"file": ("probability.txt", NOTES, "text/plain")})
    assert r.status_code == 201

    r = client.post("/api/ask", json={"question": "What does mutually exclusive mean?"})
    body = r.json()
    assert r.status_code == 200
    assert body["sources"][0]["doc"] == "probability.txt"
    assert "[1]" in body["answer"]


def test_question_not_in_notes(client):
    client.post("/api/documents", files={"file": ("probability.txt", NOTES, "text/plain")})
    body = client.post("/api/ask", json={"question": "Who won the 1998 World Cup?"}).json()
    assert body["answer"] == NOT_FOUND
    assert body["sources"] == []


def test_bad_upload_gets_a_clear_error(client):
    r = client.post("/api/documents", files={"file": ("photo.png", b"\x89PNG", "image/png")})
    assert r.status_code == 400
    assert "Supported" in r.json()["detail"]


def test_ai_failure_returns_502_not_a_crash():
    class BrokenWriter:
        def answer(self, question, sources):
            raise ConnectionError("API down")

    client = TestClient(create_app(StudyHelper(writer=BrokenWriter())))
    client.post("/api/documents", files={"file": ("probability.txt", NOTES, "text/plain")})
    r = client.post("/api/ask", json={"question": "What is variance?"})
    assert r.status_code == 502
