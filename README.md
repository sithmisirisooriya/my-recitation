# My Recitation

Upload your class notes (PDF, .txt or .md), ask questions in plain English, and get short answers that cite the exact page they came from. If the answer isn't in your notes, it says so instead of making something up.

## How it works

```
 Browser (static/index.html)
    │  upload a file / ask a question  (HTTP + JSON)
    ▼
 Web layer (main.py)          routes, input checks, error codes
    │
    ▼
 Core logic (service.py)      "add notes", "ask"; knows nothing about the web
    │                 │
    ▼                 ▼
 ingest.py         retrieve.py               llm.py
 file → text →     TF-IDF search: which      writes the answer from those
 ~200-word chunks  chunks match the question chunks (Claude API, or offline mode)
```

When you ask a question:

1. **Retrieve.** The question is compared with every chunk of your notes using TF-IDF and cosine similarity, and the top 4 matches are kept.
2. **Check.** If nothing matches well enough, the app answers "not in your notes" right away, with no AI call.
3. **Generate.** The matching chunks are numbered and sent to Claude, with instructions to answer only from them and cite them as [1], [2].
4. **Show.** The page turns each [n] into a clickable chip that highlights the source passage.

## Design choices

- **Layers that each do one job.** The web layer, the core logic, search and the AI call are separate files. The core logic could sit behind a different interface (a command-line tool, a chat bot) without changes.
- **The AI model is swappable.** Anything with an `answer(question, sources)` method works. That's how the tests run without an API key, and how you'd switch models.
- **TF-IDF for search.** It's simple, needs no extra service, and every match can be explained. Embedding-based search would handle synonyms better, so it's the first upgrade on the list.
- **Grounded answers.** The model only sees your notes and must cite them, so you can check every claim.
- **Failures are handled.** Unsupported files and scanned PDFs with no text get clear messages, and if the AI service is down the app returns an error instead of crashing.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

export ANTHROPIC_API_KEY=your-key   # optional; without it the app runs in offline mode
uvicorn app.main:app --reload
```

Open http://localhost:8000.

Run the tests with `pytest`.

## What I'd add next

- Embedding-based search, so a question about "spread" finds notes that say "variance"
- Saving uploaded notes to disk or a database, so they survive a restart (right now they're kept in memory)
- Separate notes per user or per class
- OCR for scanned PDFs
