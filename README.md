# My Recitation

A study app built on your own class materials. Upload your lectures and textbook, and My Recitation:

- **answers questions** from your notes, citing the exact page,
- breaks each lecture into **concepts** and teaches them in short daily sessions with worked examples,
- **quizzes you** and tracks how well you know each concept,
- brings each concept back **right before you're likely to forget it**,
- builds a **day-by-day study plan** for your exam date,
- makes **cheat sheets** from chosen lectures, chosen topics or the whole class,
- finds **the textbook and lecture problems most similar** to any question.

Each class is kept separate, so you can study for several exams at once.

## How it's built

```
 Browser (static/index.html)
    │  HTTP + JSON
    ▼
 Web layer (main.py)            routes, input checks, error codes
    │
    ▼
 Core logic (service.py)        classes, documents, concepts, quizzes, plans; knows nothing about the web
    │
    ├── db.py         SQLite storage: classes, documents, chunks, concepts, review history
    ├── ingest.py     file → text → ~200-word chunks; spots practice-problem sections
    ├── retrieve.py   TF-IDF search, one index per class
    ├── memory.py     the forgetting model
    ├── planner.py    exam → day-by-day plan
    └── llm.py        everything the AI writes (Claude API, or offline mode)
```

### The forgetting model (`memory.py`)

Every concept you've learned has an **interval** $I$: the number of days until your chance of remembering it drops to 90%. Predicted recall $t$ days after your last review is

$$R(t) = 0.9^{\,t/I}$$

so $R(I) = 0.9$. A concept comes back on the day $R$ would fall below 90%. After each review:

| Result | New interval |
|---|---|
| Got it | $I \times (1 + 1.3 \cdot 0.85^{\text{lapses}})$, so ×2.3 if you've never missed it |
| Unsure | $I \times 1.2$ |
| Missed | $\max(1, 0.4\,I)$, and the miss is counted |

The growth factor shrinks with every miss, so concepts **you** find hard come back more often. With an exam date, nothing is scheduled after the exam, and in the last two days any concept whose predicted recall *on exam day* is under 95% comes back once more.

### The study planner (`planner.py`)

Given an exam date, it counts the study days, keeps the last ~20% (1 to 3 days) for review only, spreads the concepts you haven't learned evenly over the rest in lecture order, and runs the forgetting model forward to estimate each day's reviews. It's rebuilt every time, so if you skip a day the remaining concepts are reshuffled over the days left.

### Search (`retrieve.py`)

Each chunk and each question becomes a TF-IDF vector, and chunks are ranked by cosine similarity $\cos\theta = \frac{q \cdot d}{\lVert q\rVert\,\lVert d\rVert}$. "Similar problems" uses the same search, limited to chunks that look like exercises (headings like "Exercises 2.4" and task words like *find*, *compute*, *show that*).

## Design choices

- **Layers that each do one job.** The math (forgetting model, planner) is plain Python with no web or database code, so it's easy to test and explain.
- **The AI model is swappable.** Everything the AI writes goes through one `Writer` interface. Offline mode implements the same interface without AI, so the app and its tests run with no API key.
- **Grounded answers.** The model only sees numbered passages from your notes and must cite them, so every claim can be checked against a page.
- **Textbooks are a reference, not a syllabus.** Lectures and notes become concepts to study; textbooks are used for answers and practice problems. That keeps the daily plan tied to what your class actually covers.
- **Failures are handled.** Bad files get clear messages, a failed AI call returns an error instead of crashing, and if concept extraction fails the app falls back to one concept per page.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=your-key   # optional; without it the app runs in offline mode
uvicorn app.main:app --reload
```

Open http://localhost:8000. Data is saved in `data/recitation.db` (change it with `RECITATION_DB`).

Run the tests with `pytest`.

**On Render's free tier**, the disk is wiped whenever the app restarts or sleeps, so saved classes don't last. That's fine for a demo. For real use, attach a persistent disk or switch to a hosted database.

## What I'd add next

- Embedding-based search, so a question about "spread" finds notes that say "variance"
- User accounts, so each person has their own classes
- OCR for scanned PDFs
- Learning each student's forgetting rate from their review history instead of using fixed multipliers
