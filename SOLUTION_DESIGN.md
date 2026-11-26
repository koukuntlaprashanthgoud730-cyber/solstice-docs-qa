# Solstice Learning: Docs Q&A Assistant (Solution Design)

*FDE Assessment 2 · Case Study 5*

## 1. The problem, in our words

Solstice Learning sells a course platform to corporate training teams. New admins keep asking Support
the same handful of questions, about password resets, export limits and billing cycles. Every answer is already in the docs, but
admins don't search them. Elena Torres (Head of Support) wants an admin to type a plain-English
question and get an answer **pulled from the documentation**. Her one hard requirement: **if the docs don't
cover it, say "I don't have an answer for that" instead of making something up.**

So the success metric is **trust first, deflection second.** A wrong answer that sounds confident costs more
than an honest "no". It sends an admin down the wrong path, creates a second ticket and teaches
them not to use the tool. Every design choice below favours precision over recall.

## 2. Assumptions

| # | Assumption | Why it matters |
|---|---|---|
| A1 | The corpus is small (6 articles today, likely tens to low hundreds), English, and changes weekly at most. | An in-process keyword index is enough. No vector DB is needed for v1. |
| A2 | Questions are short, single-intent, and use the same vocabulary as the docs ("reset password", "export limit"). | Lexical retrieval (BM25) is a strong baseline, and its main weakness (synonyms) is visible and measurable. |
| A3 | **Abstaining is always safer than guessing.** | The gate's thresholds are tuned to refuse a borderline match rather than answer it. |
| A4 | Answers should be traceable: every answer shows its source article. | The default answer is verbatim sentences. An LLM is optional and bounded. |
| A5 | No customer data or PII is involved. The admins are authenticated elsewhere. | v1 has no auth layer. The query log stores only the question text. |
| A6 | Reviewers may not have MongoDB, Docker or an API key. | The app must run with only `pip install`. Mongo and the LLM are optional upgrades. |

## 3. What was wrong with the starter (`docs_qa_utils.py`)

| # | Bug | Effect | Fix (in `backend/retrieval.py`) |
|---|---|---|---|
| 1 | Chunk count from `len(text) // 400` | Drops the tail of every article. **Docs under 400 chars get zero chunks, so D-02 is never searchable.** | Sentence chunker (4 sentences, 1 overlap) that always emits a final window. Tests check that every sentence of every doc is indexed. |
| 2 | Fixed-width character slicing | Cuts words and sentences in half ("pass" / "word"), so matches are missed and answers come out garbled. | Chunks are built only from whole sentences. |
| 3 | Unweighted Jaccard, no stopwords | "How do I…" words dominate the overlap. A rare, decisive word like *password* counts the same as *the*. | Stopword filter, light suffix stemmer (`resetting → reset`, `exports → export`) and **BM25** (IDF-weighted, length-normalised). |
| 4 | Titles ignored | The most informative text in each article ("Billing Cycles and Invoices") is never searched. | Title tokens are added to every chunk of that article with **2× weight**. |
| 5 | No abstention | The top chunk is always returned, however weak, which is exactly what Elena asked us not to do. | **Dual gate:** answer only if BM25 ≥ 1.6 **and** at least 50% of the question's meaningful terms appear in the winning passage. |

The two conditions in the gate cover different failures. Score alone passes **near-misses**: "Can I export reports to
Google Sheets?" scores 5.5 against the export article, but only 40% of its terms are present, so it abstains.
Coverage alone passes **thin matches** where a single common word overlaps.

## 4. Architecture

```
 Browser ── AngularJS 1.8 SPA (served at /) ─────────────────────────────────────────┐
   Ask tab · example chips · answer card (source, BM25 meter, matched terms)          │
   Abstention card · Indexed Docs tab · Doc Gaps Analytics tab                        │
        │  JSON over HTTP                                                             │
        ▼                                                                             │
 FastAPI  (backend/main.py: thin HTTP layer)                                          │
   GET /api/health  GET /api/docs  GET /api/examples  POST /api/ask  GET /api/analytics/gaps
        │
        ▼
 AssistantService (backend/service.py)  ── logs every query ──►  DocsRepository
        │                                                          ├─ MongoDB (docs, query_logs)
        ▼                                                          └─ fallback: in-memory + JSON file
 DocsQAEngine (backend/retrieval.py)                                  (auto if Mongo is unreachable
   normalise ─► BM25 over sentence chunks (title ×2) ─► GATE ──┐       within 1.5 s or dies mid-run)
                                                     fail ─────┴─► "I don't have an answer…" + log as gap
                                                     pass ─► extract best sentence(s) verbatim
                                                             └─(optional) LLM rewrite, temp 0, article-only
                                                                 prompt; "INSUFFICIENT_CONTEXT" ⇒ abstain;
                                                                 any API error ⇒ keep extractive answer
```

Docs are seeded idempotently from `data/docs.json` at startup (upsert by `doc_id`). The index is rebuilt
from the repository, so MongoDB is the source of truth when it is present.

## 5. Trade-offs

| Decision | Chosen | Alternative | Why, for this customer now |
|---|---|---|---|
| Retrieval | **BM25 + title boost** | Dense embeddings | Six short articles with matching vocabulary. BM25 is exact, explainable ("matched: *billing, cycle, renew*") and needs no model download. Embeddings would close the synonym gap but make abstention thresholds harder to reason about. |
| Answer form | **Extractive sentences** (LLM optional) | Always-on LLM | Verbatim text cannot hallucinate and is free. The LLM only runs *after* the gate passes, sees only the winning article, and can still refuse. |
| Threshold | **Conservative (1.6 / 50%)** | Lower, to answer more | Elena values "I don't know" over a wrong answer. Each false abstention is logged in the Gaps tab, so we can see what it costs. A false answer leaves no trace. |
| Storage | **MongoDB + automatic fallback** | Mongo-only, or SQLite | Mongo matches the stated stack and fits JSON articles and logs. The fallback means a reviewer's laptop never fails on a missing service. |
| Granularity | **Answer from one article** | Multi-doc synthesis | Questions are single-intent. One source keeps citations honest. |

## 6. Results

`python evaluate.py` runs the 5 provided questions plus 5 edge cases: the short doc D-02, D-04 vs D-05
disambiguation via the title boost, a near-miss and an off-topic question. Current result: **10/10.**
`pytest` adds unit tests for every bug fix, the gate, extraction grounding, the LLM fallback paths,
the storage fallback and the HTTP API.

## 7. With more time, data or budget

1. **Golden eval set from real tickets.** Label ~200 historical Support questions with their answering article (or "not
   covered"), then calibrate the two thresholds on a precision/recall curve instead of by hand.
2. **Hybrid retrieval.** Fuse BM25 with small embeddings via Reciprocal Rank Fusion to close the synonym gap
   ("didn't get the email" vs "does not arrive"), and add a cross-encoder reranker on the top 10.
3. **Doc-gap loop for Elena's team.** Cluster the unanswered questions weekly, send them to the docs owner, and
   track deflection rate per article. This turns abstentions into a writing backlog.
4. **Multi-hop answers.** Questions that span articles ("can a Manager change billing?") need answers synthesised from
   two cited passages.
5. **Production hardening.** SSO-gated access, rate limiting, incremental re-indexing on doc publish, and a
   "was this helpful?" signal fed back into the eval set.

## 8. Questions we would put to Elena

- Should abstentions open a Support ticket automatically, or just show the escalation link?
- Who owns the docs? They should be the people who see the Doc Gaps report.
- Is a partly answered question (where the article covers only part of it) acceptable, or should it abstain too?
