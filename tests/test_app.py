"""Tests for My Recitation. They use the offline writer and an in-memory
database, so they need no API key, no internet and leave no files behind."""

from datetime import date, timedelta

import pytest
from fastapi.testclient import TestClient

from app import memory, planner
from app.db import Database
from app.ingest import UnsupportedFileError, chunk_document, looks_like_exercise, split_text
from app.llm import OfflineWriter
from app.main import create_app
from app.service import NOT_FOUND, Recitation

DAY0 = date(2026, 12, 11)

LECTURES = {
    "lecture1.txt": b"Conditional probability. The conditional probability of A given B is P(A and B) divided by P(B) "
                    b"whenever P(B) is positive. Conditioning shrinks the sample space to the outcomes inside B.",
    "lecture2.txt": b"Independence. Two events are independent when knowing one happened does not change the probability "
                    b"of the other, which means P(A and B) equals P(A) times P(B).",
    "lecture3.txt": b"Bayes rule. Bayes rule reverses conditioning, turning a likelihood and a prior into a posterior "
                    b"probability, and it explains why rare diseases give many false positive tests.",
    "lecture4.txt": b"Expectation. The expected value of a discrete random variable is the weighted average of its values, "
                    b"where each value is weighted by its probability of occurring.",
}
TEXTBOOK = (
    b"Chapter 2 explains how conditional probability measures uncertainty after new information arrives. "
    b"Exercises 2.4. Find the probability that a card is a king given that it is a face card. "
    b"Compute the conditional probability that two dice sum to eight given that the first die shows three. "
    b"Show that P(A given B) equals P(A) when the events are independent."
)


class Clock:
    def __init__(self):
        self.day = DAY0

    def __call__(self):
        return self.day


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def client(clock):
    return TestClient(create_app(Recitation(Database(), OfflineWriter(), today=clock)))


def make_class(client, name="Probability"):
    return client.post("/api/classes", json={"name": name}).json()["id"]


def upload(client, class_id, name, data, kind="lecture"):
    r = client.post(f"/api/classes/{class_id}/documents", files={"file": (name, data, "text/plain")}, data={"kind": kind})
    assert r.status_code == 201, r.text
    return r.json()


def setup_class(client):
    cid = make_class(client)
    for name, text in LECTURES.items():
        upload(client, cid, name, text)
    upload(client, cid, "textbook.txt", TEXTBOOK, kind="textbook")
    return cid


# ------------------------------------------------------------ reading files

def test_split_text_overlaps_and_covers_everything():
    pieces = split_text(" ".join(f"w{i}" for i in range(450)), max_words=200, overlap=40)
    assert len(pieces) == 3
    assert pieces[0].split()[-40:] == pieces[1].split()[:40]
    assert pieces[-1].split()[-1] == "w449"


def test_unsupported_file_type():
    with pytest.raises(UnsupportedFileError):
        chunk_document("photo.png", b"...")


def test_exercise_detection():
    assert looks_like_exercise("Exercises 1.2. Find the mean. Compute the variance.")
    assert not looks_like_exercise("The mean is the average value of a random variable.")


# ------------------------------------------------------- the forgetting model

def test_recall_is_90_percent_after_one_interval():
    assert memory.recall(5, 0) == 1
    assert memory.recall(5, 5) == pytest.approx(0.9)
    assert memory.recall(5, 10) == pytest.approx(0.81)


def test_update_grows_shrinks_and_adapts():
    assert memory.update(1.0, 0, "got") == (pytest.approx(2.3), 0)
    assert memory.update(10.0, 0, "missed") == (4.0, 1)
    assert memory.update(1.0, 0, "missed") == (1.0, 1)          # never below a day
    # A concept you've missed before grows more slowly than one you haven't.
    assert memory.update(4.0, 2, "got")[0] < memory.update(4.0, 0, "got")[0]


def test_reviews_never_land_on_or_after_the_exam():
    exam = DAY0 + timedelta(days=5)
    assert memory.next_due(DAY0, 30, exam) == exam - timedelta(days=1)


def test_final_days_top_up_shaky_concepts():
    exam = DAY0 + timedelta(days=2)
    # Interval 3 days, last seen 2 days ago: not due yet, but only ~84% on exam day.
    assert memory.is_due(3.0, DAY0 - timedelta(days=2), DAY0, exam)
    assert not memory.is_due(3.0, DAY0 - timedelta(days=2), DAY0, None)


# ---------------------------------------------------------------- the planner

def test_split_evenly():
    assert planner.split_evenly([1, 2, 3, 4, 5, 6, 7], 3) == [[1, 2, 3], [4, 5], [6, 7]]


def test_plan_for_exam_in_9_days():
    concepts = [planner.PlannedConcept(i, f"c{i}", None, None, 0, None) for i in range(14)]
    days = planner.build_plan(concepts, DAY0, DAY0 + timedelta(days=9))
    assert len(days) == 9
    assert [d.kind for d in days].count("review") == 2
    assert sorted(i for d in days for i in d.new) == list(range(14))   # every concept placed once
    assert all(not d.new for d in days if d.kind == "review")
    assert days[0].reviews == 0 and sum(d.reviews for d in days) > 0


def test_todays_list_does_not_refill_after_learning():
    learned = planner.PlannedConcept(0, "c0", 1.0, DAY0, 0, DAY0)
    rest = [planner.PlannedConcept(i, f"c{i}", None, None, 0, None) for i in range(1, 6)]
    exam = DAY0 + timedelta(days=3)
    assert 0 in planner.todays_new([learned] + rest, DAY0, exam)


# ------------------------------------------------------------- the whole app

def test_classes_keep_notes_separate(client):
    prob = setup_class(client)
    diffeq = make_class(client, "Diff Eq")
    upload(client, diffeq, "odes.txt", b"A separable differential equation can be solved by integrating both sides.")
    body = client.post(f"/api/classes/{diffeq}/ask", json={"question": "what is bayes rule"}).json()
    assert body["answer"] == NOT_FOUND
    body = client.post(f"/api/classes/{prob}/ask", json={"question": "what is bayes rule"}).json()
    assert body["sources"][0]["doc"] == "lecture3.txt"


def test_lectures_get_concepts_textbooks_do_not(client):
    cid = setup_class(client)
    docs = {d["name"]: d for d in client.get(f"/api/classes/{cid}/documents").json()}
    assert docs["lecture1.txt"]["concepts"] >= 1
    assert docs["textbook.txt"]["concepts"] == 0
    assert docs["textbook.txt"]["kind"] == "textbook"


def test_similar_problems_come_from_textbook_exercises(client):
    cid = setup_class(client)
    r = client.post(f"/api/classes/{cid}/similar",
                    json={"text": "probability of a king given a face card", "kinds": ["textbook"]}).json()
    assert r and r[0]["doc"] == "textbook.txt"


def test_quiz_then_review_updates_memory(client):
    cid = setup_class(client)
    quiz = client.post(f"/api/classes/{cid}/quiz", json={"mode": "class", "n": 3}).json()
    assert len(quiz["questions"]) == 3
    q = quiz["questions"][0]
    assert q["options"][q["answer"]] and q["concept_id"]

    after = client.post(f"/api/concepts/{q['concept_id']}/review", json={"result": "missed"}).json()
    assert after["started"] and after["lapses"] == 1


def test_review_list_puts_due_concepts_first(client, clock):
    cid = setup_class(client)
    ids = [c["id"] for c in client.get(f"/api/classes/{cid}/review").json()["items"]]
    client.post(f"/api/concepts/{ids[0]}/learned")
    client.post(f"/api/concepts/{ids[1]}/learned")
    client.post(f"/api/concepts/{ids[1]}/review", json={"result": "got"})   # stronger
    clock.day = DAY0 + timedelta(days=1)
    review = client.get(f"/api/classes/{cid}/review").json()
    assert review["items"][0]["id"] == ids[0] and review["items"][0]["due"]
    assert review["due"] == 1


def test_exam_plan_and_today(client):
    cid = setup_class(client)
    assert client.put(f"/api/classes/{cid}/exam", json={"exam_date": "2026-12-10"}).status_code == 400  # in the past
    client.put(f"/api/classes/{cid}/exam", json={"exam_date": (DAY0 + timedelta(days=9)).isoformat()})

    plan = client.get(f"/api/classes/{cid}/plan").json()
    assert len(plan["days"]) == 9
    today = client.get(f"/api/classes/{cid}/today").json()
    assert today["days_to_exam"] == 9
    assert [c["id"] for c in today["new"]] == [c["id"] for c in plan["days"][0]["new"]]

    first = today["new"][0]["id"]
    lesson = client.get(f"/api/concepts/{first}/lesson").json()
    assert lesson["explanation"] and lesson["sources"]
    client.post(f"/api/concepts/{first}/learned")
    again = client.get(f"/api/classes/{cid}/today").json()
    assert first in [c["id"] for c in again["new"]]      # still listed today, now marked learned


def test_cheat_sheet_whole_class_by_docs_and_by_topic(client):
    cid = setup_class(client)
    whole = client.post(f"/api/classes/{cid}/cheatsheet", json={}).json()
    assert whole["title"] == "Probability" and whole["sources"]

    lecture3 = next(d["id"] for d in client.get(f"/api/classes/{cid}/documents").json() if d["name"] == "lecture3.txt")
    by_doc = client.post(f"/api/classes/{cid}/cheatsheet", json={"doc_ids": [lecture3]}).json()
    assert {s["doc"] for s in by_doc["sources"]} == {"lecture3.txt"}

    by_topic = client.post(f"/api/classes/{cid}/cheatsheet", json={"topics": ["expected value"]}).json()
    assert by_topic["sources"][0]["doc"] == "lecture4.txt"


def test_deleting_a_document_removes_its_concepts(client):
    cid = setup_class(client)
    doc = client.get(f"/api/classes/{cid}/documents").json()[0]
    before = len(client.get(f"/api/classes/{cid}/review").json()["items"])
    client.delete(f"/api/documents/{doc['id']}")
    after = len(client.get(f"/api/classes/{cid}/review").json()["items"])
    assert after == before - doc["concepts"]


def test_bad_inputs_get_clear_errors(client):
    cid = make_class(client)
    r = client.post(f"/api/classes/{cid}/documents", files={"file": ("photo.png", b"\x89PNG", "image/png")})
    assert r.status_code == 400
    r = client.post(f"/api/classes/{cid}/documents", files={"file": ("a.txt", b"hello there", "text/plain")},
                    data={"kind": "poster"})
    assert r.status_code == 400
    assert client.get("/api/classes/999/documents").status_code == 404
    assert client.post("/api/classes", json={"name": "Probability"}).status_code == 400   # duplicate


def test_ai_failure_returns_502_not_a_crash(clock):
    class BrokenWriter(OfflineWriter):
        def answer(self, question, sources):
            raise ConnectionError("API down")

    client = TestClient(create_app(Recitation(Database(), BrokenWriter(), today=clock)))
    cid = make_class(client)
    upload(client, cid, "lecture1.txt", LECTURES["lecture1.txt"])
    assert client.post(f"/api/classes/{cid}/ask", json={"question": "conditional probability"}).status_code == 502


# ---------------------------------------------- reading Claude's replies (no network)

class FakeClaude:
    """Stands in for Anthropic's client and returns a canned reply."""
    def __init__(self, reply):
        self.reply = reply
        self.messages = self

    def create(self, **kwargs):
        block = type("Block", (), {"type": "text", "text": self.reply})()
        return type("Response", (), {"content": [block]})()


def claude_with(reply):
    from app.llm import ClaudeWriter
    writer = ClaudeWriter.__new__(ClaudeWriter)   # skip __init__, which needs an API key
    writer.client, writer.model = FakeClaude(reply), "test"
    return writer


def test_claude_quiz_reply_with_extra_words_and_a_bad_item():
    from app.ingest import Chunk
    src = [Chunk(1, 1, "l.pdf", "lecture", 1, "text", False)]
    reply = ('Here you go:\n[{"concept": 1, "question": "Q?", "options": ["a","b","c","d"], "answer": 2, '
             '"explanation": "because [1]", "source": 1}, {"concept": 9, "question": "broken"}]')
    questions = claude_with(reply).quiz([("Bayes", src)], src)
    assert len(questions) == 1 and questions[0]["answer"] == 2


def test_claude_concepts_and_lesson_replies():
    from app.ingest import Chunk
    src = [Chunk(1, 1, "l.pdf", "lecture", 1, "text", False)]
    concepts = claude_with('[{"name": "Bayes rule", "summary": "s", "sources": [1]}, {"oops": 1}]').concepts("l.pdf", src)
    assert [c["name"] for c in concepts] == ["Bayes rule"]
    lesson = claude_with('{"explanation": "E [1]", "examples": [{"question": "q", "solution": "s"}]}').lesson("Bayes", src)
    assert lesson["examples"][0]["solution"] == "s"


def test_home_page_class_summaries(client):
    cid = setup_class(client)
    client.put(f"/api/classes/{cid}/exam", json={"exam_date": (DAY0 + timedelta(days=5)).isoformat()})
    first = client.get(f"/api/classes/{cid}/review").json()["items"][0]["id"]
    client.post(f"/api/concepts/{first}/learned")
    card = client.get("/api/classes").json()[0]
    assert card["documents"] == 5 and card["concepts"] >= 4
    assert card["studied"] == 1 and card["due"] == 0 and card["days_to_exam"] == 5
