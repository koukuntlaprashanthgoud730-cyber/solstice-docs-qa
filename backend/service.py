"""Framework-free application service. main.py is a thin FastAPI wrapper around this class,
which keeps the business logic testable without a web server."""
from __future__ import annotations

import logging
from collections import OrderedDict
from datetime import datetime, timezone
from typing import List, Optional

from backend.config import Settings, get_settings
from backend.database import DocsRepository
from backend.models import AskResponse, GapsResponse, HealthResponse, QueryLog, UnansweredQuestion
from backend.retrieval import DocsQAEngine
from backend.seed import load_questions, seed_repository

logger = logging.getLogger("solstice.service")


class AssistantService:
    def __init__(self, settings: Optional[Settings] = None, repo: Optional[DocsRepository] = None):
        self.settings = settings or get_settings()
        s = self.settings
        self.repo = repo or DocsRepository(s.mongo_uri, s.mongo_db, s.mongo_timeout_ms, s.use_mongo,
                                           s.fallback_log_path)
        seed_repository(self.repo, s.docs_path)
        self.rebuild_index()

    def rebuild_index(self) -> None:
        s = self.settings
        self.engine = DocsQAEngine(self.repo.list_docs(), s.min_bm25_score, s.min_query_coverage)

    # ------------------------------------------------------------------ endpoints
    def health(self) -> HealthResponse:
        s = self.settings
        return HealthResponse(status="ok", storage=self.repo.mode, doc_count=len(self.engine.docs),
                              chunk_count=len(self.engine.chunks), llm_available=s.llm_available,
                              min_bm25_score=s.min_bm25_score, min_query_coverage=s.min_query_coverage)

    def docs(self) -> List[dict]:
        return self.repo.list_docs()

    def examples(self) -> List[dict]:
        return [{"id": q["id"], "question": q["question"]} for q in load_questions(self.settings.examples_path)]

    def ask(self, question: str, use_llm: bool = False) -> AskResponse:
        question = question.strip()
        s = self.settings
        r = self.engine.answer(question, use_llm=use_llm, api_key=s.openai_api_key, model=s.openai_model,
                               base_url=s.openai_base_url)
        resp = AskResponse(question=question, answered=r.answered, answer=r.answer, source_doc_id=r.source_doc_id,
                           source_title=r.source_title, confidence=r.confidence, coverage=r.coverage,
                           matched_terms=r.matched_terms, mode=r.mode, abstain_reason=r.abstain_reason)
        log = QueryLog(question=question, answered=r.answered, source_doc_id=r.source_doc_id,
                       confidence=r.confidence, coverage=r.coverage, mode=r.mode, abstain_reason=r.abstain_reason,
                       timestamp=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        try:
            self.repo.log_query(log.model_dump())
        except Exception as exc:  # logging must never break answering
            logger.warning("Failed to log query: %s", exc)
        return resp

    def gaps(self, limit: int = 20) -> GapsResponse:
        logs = self.repo.list_logs()
        total = len(logs)
        answered = sum(1 for l in logs if l.get("answered"))
        abstained_logs = [l for l in logs if not l.get("answered")]
        grouped: "OrderedDict[str, dict]" = OrderedDict()
        for l in abstained_logs:
            key = " ".join(l["question"].lower().split()).rstrip("?.! ")
            g = grouped.setdefault(key, {"question": l["question"], "count": 0, "last_asked": l["timestamp"]})
            g["count"] += 1
            g["last_asked"] = max(g["last_asked"], l["timestamp"])
        # most-asked first; most recent first among equals
        top = sorted(grouped.values(), key=lambda g: (g["count"], g["last_asked"]), reverse=True)[:limit]
        return GapsResponse(
            total_queries=total, answered=answered, abstained=total - answered,
            deflection_rate=round(answered / total, 3) if total else 0.0,
            top_unanswered=[UnansweredQuestion(**g) for g in top],
            recent_abstained=[QueryLog(**l) for l in reversed(abstained_logs[-limit:])],
        )
