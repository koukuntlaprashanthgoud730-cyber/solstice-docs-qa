"""Service + repository tests (no web framework needed): storage fallback, seeding, query logging,
doc-gap analytics."""
import json

import pytest

from backend.config import get_settings
from backend.database import MODE_FALLBACK, DocsRepository
from backend.seed import load_docs, load_questions, seed_repository
from backend.service import AssistantService


@pytest.fixture
def service(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_MONGO", "0")
    monkeypatch.setenv("FALLBACK_LOG_PATH", str(tmp_path / "logs.json"))
    return AssistantService(get_settings())


def test_unreachable_mongo_falls_back_quickly():
    repo = DocsRepository("mongodb://127.0.0.1:1", timeout_ms=300, use_mongo=True)
    assert repo.mode == MODE_FALLBACK


def test_seed_is_idempotent():
    repo = DocsRepository(use_mongo=False)
    path = get_settings().docs_path
    seed_repository(repo, path)
    seed_repository(repo, path)
    assert repo.count_docs() == len(load_docs(path)) == 6


def test_loader_accepts_alternative_json_shapes(tmp_path):
    p = tmp_path / "docs.json"
    p.write_text(json.dumps({"documents": [{"id": "X-1", "title": "T", "content": "Hello there."}]}))
    assert load_docs(p) == [{"doc_id": "X-1", "title": "T", "body": "Hello there."}]
    q = tmp_path / "q.json"
    q.write_text(json.dumps({"questions": ["How?", {"id": "A", "text": "Why?", "expected": None}]}))
    loaded = load_questions(q)
    assert loaded[0]["question"] == "How?" and loaded[0]["has_expected"] is False
    assert loaded[1]["id"] == "A" and loaded[1]["has_expected"] is True


def test_health(service):
    h = service.health()
    assert h.status == "ok" and h.storage == MODE_FALLBACK and h.doc_count == 6 and h.chunk_count >= 6


def test_ask_logs_and_gaps_aggregate(service):
    service.ask("How do I reset my password?")
    service.ask("Can I integrate Solstice with Salesforce?")
    service.ask("can i integrate solstice with salesforce")
    service.ask("Is there a mobile app?")
    g = service.gaps()
    assert (g.total_queries, g.answered, g.abstained) == (4, 1, 3)
    assert g.deflection_rate == 0.25
    assert g.top_unanswered[0].count == 2  # case/punctuation-insensitive grouping
    assert all(not l.answered for l in g.recent_abstained)


def test_fallback_logs_persist_to_json(service, tmp_path, monkeypatch):
    service.ask("Is there a mobile app?")
    saved = json.loads((tmp_path / "logs.json").read_text())
    assert saved[-1]["question"] == "Is there a mobile app?" and saved[-1]["answered"] is False
    # a fresh service reads the same file back
    assert AssistantService(get_settings()).gaps().total_queries == 1


def test_examples_endpoint_data(service):
    ex = service.examples()
    assert len(ex) == 5 and all("question" in e for e in ex)
