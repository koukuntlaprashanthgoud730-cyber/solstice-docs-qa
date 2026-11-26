"""HTTP-level tests with FastAPI's TestClient. Skipped automatically if fastapi/httpx are missing."""
import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    mp = pytest.MonkeyPatch()
    mp.setenv("USE_MONGO", "0")
    mp.setenv("FALLBACK_LOG_PATH", str(tmp_path_factory.mktemp("logs") / "logs.json"))
    import backend.main as main
    main._service = None  # rebuild with the test env
    with TestClient(main.app) as c:
        yield c
    main._service = None
    mp.undo()


def test_index_serves_angular_app(client):
    r = client.get("/")
    assert r.status_code == 200 and "ng-app" in r.text and "DocsQAController" in r.text
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/styles.css").status_code == 200


def test_health(client):
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert body["storage"] in ("mongodb", "in-memory-fallback")
    assert body["doc_count"] == 6 and body["chunk_count"] >= 6


def test_docs(client):
    docs = client.get("/api/docs").json()
    assert sorted(d["doc_id"] for d in docs) == ["D-01", "D-02", "D-03", "D-04", "D-05", "D-06"]


def test_examples(client):
    assert len(client.get("/api/examples").json()) == 5


@pytest.mark.parametrize("question,doc", [
    ("How do I reset my password?", "D-01"),
    ("How many rows can I export at once?", "D-03"),
    ("When does my billing cycle renew?", "D-06"),
])
def test_ask_answers_with_source(client, question, doc):
    r = client.post("/api/ask", json={"question": question})
    assert r.status_code == 200
    body = r.json()
    assert body["answered"] is True and body["source_doc_id"] == doc and body["source_title"]
    assert body["confidence"] >= 1.6 and body["matched_terms"] and body["mode"] == "extractive"


def test_ask_abstains(client):
    body = client.post("/api/ask", json={"question": "Can I integrate Solstice with Salesforce?"}).json()
    assert body["answered"] is False and body["source_doc_id"] is None and body["mode"] == "abstained"
    assert body["answer"].startswith("I don't have an answer for that")


def test_ask_validates_input(client):
    assert client.post("/api/ask", json={"question": ""}).status_code == 422
    assert client.post("/api/ask", json={}).status_code == 422


def test_gaps_reflect_logged_queries(client):
    client.post("/api/ask", json={"question": "Is there a mobile app for offline learning?"})
    g = client.get("/api/analytics/gaps").json()
    assert g["total_queries"] >= 1 and g["abstained"] >= 1
    assert 0.0 <= g["deflection_rate"] <= 1.0
    assert any("mobile app" in u["question"] for u in g["top_unanswered"])
