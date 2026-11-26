# Solstice Learning: Docs Q&A Assistant

Admins ask a question in plain English and get an answer quoted from the Solstice documentation, with
the source article cited. **If the docs don't cover the question, the assistant says so instead of guessing.**
Every unanswered question is logged so Support can see what the docs are missing.

Stack: **AngularJS 1.8** (CDN) · **Python FastAPI** · **MongoDB** (optional; the app falls back automatically) ·
BM25 retrieval with a dual abstention gate · optional grounded LLM synthesis.
Design rationale: [`SOLUTION_DESIGN.md`](SOLUTION_DESIGN.md).

## Prerequisites

- Python **3.9+**
- Optional: Docker (for MongoDB) and an OpenAI API key (for LLM synthesis)
- Internet access in the browser, which loads AngularJS from a CDN

## Quick start (no MongoDB needed)

**Windows (PowerShell)**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn backend.main:app --reload
```

Open **http://127.0.0.1:8000**. The header badge shows `In-memory fallback`. Query logs are kept in
`data/query_logs.local.json`, so the Doc Gaps tab survives restarts.

## With MongoDB

```bash
docker compose up -d                 # MongoDB 7 on localhost:27017
uvicorn backend.main:app --reload    # header badge now shows "MongoDB"
```

The app probes `MONGO_URI` with a 1.5 s timeout. If MongoDB is down, or stops mid-run, it logs a warning and
continues with the in-memory store. Nothing breaks.

## Evaluate and test

```bash
python evaluate.py        # 5 example questions + 5 edge cases; exit code 0 only if all pass
python evaluate.py -v     # also prints every answer
pytest -v                 # unit tests + service tests + FastAPI TestClient API tests
```

`evaluate.py` and the retrieval tests use only the standard library. You can run them before installing anything.

## Optional: grounded LLM synthesis

```bash
# Windows: $env:OPENAI_API_KEY="sk-..."      macOS/Linux: export OPENAI_API_KEY=sk-...
uvicorn backend.main:app --reload    # then tick "Use LLM synthesis" in the UI
python evaluate.py --use-llm
```

The LLM is called **only after** the abstention gate passes. It sees **only** the winning article, runs at
`temperature=0`, and is told to reply `INSUFFICIENT_CONTEXT` (which becomes an abstention) if the article doesn't answer the question.
If no key is set, or the call fails, the assistant returns the extractive answer. It uses `urllib`, so no SDK is needed.

## Configuration (environment variables)

| Variable | Default | Purpose |
|---|---|---|
| `MONGO_URI` | `mongodb://localhost:27017` | MongoDB connection |
| `MONGO_DB` | `solstice_docs_qa` | Database name |
| `USE_MONGO` | `1` | `0` skips the MongoDB probe |
| `MIN_BM25_SCORE` | `1.6` | Gate 1: minimum BM25 score of the best passage |
| `MIN_QUERY_COVERAGE` | `0.5` | Gate 2: share of meaningful question terms found in that passage |
| `OPENAI_API_KEY` | *(empty)* | Enables LLM synthesis |
| `OPENAI_MODEL` | `gpt-4o-mini` | Model for synthesis |
| `FALLBACK_LOG_PATH` | `data/query_logs.local.json` | Where the fallback store saves query logs (empty = memory only) |

## API

| Method | Path | Returns |
|---|---|---|
| GET | `/` | AngularJS app |
| GET | `/api/health` | status, storage backend, doc and chunk counts, thresholds |
| GET | `/api/docs` | all indexed articles |
| GET | `/api/examples` | example questions |
| POST | `/api/ask` `{"question": "...", "use_llm": false}` | `answered`, `answer`, `source_doc_id`, `source_title`, `confidence`, `coverage`, `matched_terms`, `mode`, `abstain_reason` |
| GET | `/api/analytics/gaps` | totals, deflection rate, top unanswered questions, recent abstentions |

Interactive docs: http://127.0.0.1:8000/docs

## Project layout

```
backend/   config.py · models.py · database.py (Mongo + fallback) · seed.py · retrieval.py (engine)
           service.py (framework-free app logic) · main.py (FastAPI)
frontend/  index.html · app.js (DocsQAController) · styles.css
data/      docs.json · example_questions.json · edge_cases.json
tests/     test_retrieval.py · test_service.py · test_api.py
evaluate.py · requirements.txt · docker-compose.yml · SOLUTION_DESIGN.md
```

## Known limitations

- **Synonym gap.** Retrieval is lexical. "I never *got* the reset email" finds the right article (D-01), but the
  extracted sentence is the reset procedure, not the "email does not arrive" troubleshooting line, because
  *got* ≠ *arrive*. Embeddings or hybrid retrieval would fix this (see the roadmap).
- **Single-article answers.** A question that needs facts from two articles gets the best single article, or abstains.
- **Static thresholds.** 1.6 / 50% were chosen by hand on a 10-question set. BM25 scores drift as the corpus grows, so
  the thresholds should be recalibrated on a labelled set of real questions before scaling.
- **Light stemmer.** It is rule-based and English-only. It is good enough to match variants like *exports/exporting*, but it is not a linguistic stemmer.
- **No auth or rate limiting.** That is out of scope for v1. Put the app behind the existing Solstice admin SSO before exposing it.
- **CDN dependency.** The UI needs internet access to load AngularJS. The API works offline.
