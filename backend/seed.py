"""Load the seed articles / example questions and upsert docs into the active repository.

The loader is deliberately tolerant of JSON shape so the official starter-kit files can be
dropped in without code changes: a top-level list or {"docs"|"documents"|"articles": [...]},
id in doc_id|id, text in body|content|text.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("solstice.seed")


def _unwrap(raw: Any, keys: tuple) -> List[dict]:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, dict):
        for k in keys:
            if isinstance(raw.get(k), list):
                return raw[k]
    raise ValueError("Unrecognised JSON shape: expected a list or an object wrapping a list")


def _first(d: dict, keys: tuple) -> Optional[Any]:
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def load_docs(path: Path) -> List[Dict[str, str]]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    docs = []
    for i, item in enumerate(_unwrap(raw, ("docs", "documents", "articles"))):
        doc_id = _first(item, ("doc_id", "id", "docId"))
        body = _first(item, ("body", "content", "text"))
        if doc_id is None or body is None:
            raise ValueError(f"Doc #{i} is missing an id or body field: {sorted(item)}")
        docs.append({"doc_id": str(doc_id), "title": str(item.get("title", "")).strip(), "body": str(body).strip()})
    return docs


def load_questions(path: Path) -> List[Dict[str, Any]]:
    """Returns [{"id", "question", "expected_doc_id" (may be None), "has_expected"}]."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    out = []
    for i, item in enumerate(_unwrap(raw, ("questions", "examples"))):
        if isinstance(item, str):
            item = {"question": item}
        exp_keys = ("expected_doc_id", "expected_doc", "expected", "answer_doc_id", "doc_id")
        has_expected = any(k in item for k in exp_keys)
        out.append({
            "id": str(_first(item, ("id", "question_id", "qid")) or f"Q-{i + 1}"),
            "question": str(_first(item, ("question", "text", "query")) or ""),
            "expected_doc_id": _first(item, exp_keys),
            "has_expected": has_expected,
        })
    return out


def seed_repository(repo, docs_path: Path) -> int:
    """Idempotent upsert keyed on doc_id. Returns the number of docs seeded."""
    docs = load_docs(docs_path)
    repo.upsert_docs(docs)
    logger.info("Seeded %d docs from %s into %s", len(docs), docs_path, repo.mode)
    return len(docs)
