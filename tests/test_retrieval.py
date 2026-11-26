"""Engine-level tests: chunking (bugs 1-2), normalisation + BM25 (bug 3), title boost (bug 4),
abstention gate (bug 5), grounded extraction and the optional LLM path. Standard library only."""
import io
import json

import pytest

from backend import retrieval
from backend.config import get_settings
from backend.retrieval import (ABSTENTION_MESSAGE, DocsQAEngine, chunk_sentences, query_terms, split_sentences,
                               stem, tokenize)
from backend.seed import load_docs, load_questions

SETTINGS = get_settings()
DOCS = load_docs(SETTINGS.docs_path)
DOC_BY_ID = {d["doc_id"]: d for d in DOCS}
EXPECTED = {"Q-1": "D-01", "Q-2": "D-01", "Q-3": "D-03", "Q-4": "D-06", "Q-5": None}


@pytest.fixture(scope="module")
def engine():
    return DocsQAEngine(DOCS, SETTINGS.min_bm25_score, SETTINGS.min_query_coverage)


# ---------------------------------------------------------------- bugs 1 & 2: chunking
def test_every_doc_produces_at_least_one_chunk(engine):
    indexed = {c.doc_id for c in engine.chunks}
    assert indexed == set(DOC_BY_ID), "some docs were silently dropped from the index"


def test_short_doc_d02_is_fully_indexed(engine):
    d02 = DOC_BY_ID["D-02"]
    assert len(d02["body"]) < 400, "D-02 is the short doc the starter's len(text)//400 erased"
    chunks = [c for c in engine.chunks if c.doc_id == "D-02"]
    assert len(chunks) >= 1
    assert " ".join(c.text for c in chunks).count(split_sentences(d02["body"])[-1]) >= 1


@pytest.mark.parametrize("doc_id", sorted(DOC_BY_ID))
def test_every_sentence_of_every_doc_is_indexed(engine, doc_id):
    indexed = {s for c in engine.chunks if c.doc_id == doc_id for s in c.sentences}
    for sentence in split_sentences(DOC_BY_ID[doc_id]["body"]):
        assert sentence in indexed, f"lost text in {doc_id}: {sentence!r}"


def test_trailing_sentences_of_d06_are_in_the_last_chunk(engine):
    d06_chunks = [c for c in engine.chunks if c.doc_id == "D-06"]
    last_sentence = split_sentences(DOC_BY_ID["D-06"]["body"])[-1]
    assert d06_chunks[-1].sentences[-1] == last_sentence


def test_chunks_never_split_words(engine):
    for c in engine.chunks:
        doc_sentences = split_sentences(DOC_BY_ID[c.doc_id]["body"])
        assert all(s in doc_sentences for s in c.sentences), "chunk contains a partial sentence"


def test_chunk_window_and_overlap():
    sents = [f"S{i}." for i in range(10)]
    chunks = chunk_sentences(sents, max_sentences=4, overlap=1)
    assert chunks == [sents[0:4], sents[3:7], sents[6:10]]
    assert chunk_sentences(["Only one."], 4, 1) == [["Only one."]]
    assert chunk_sentences([], 4, 1) == []
    with pytest.raises(ValueError):
        chunk_sentences(sents, max_sentences=2, overlap=2)


def test_sentence_splitter_keeps_abbreviations_like_emails_and_numbers():
    s = split_sentences("Limit is 50,000 rows. Email no-reply@x.example for help. Done!")
    assert s == ["Limit is 50,000 rows.", "Email no-reply@x.example for help.", "Done!"]


# ---------------------------------------------------------------- bug 3: normalisation + BM25
@pytest.mark.parametrize("a,b", [("reset", "resetting"), ("export", "exports"), ("export", "exporting"),
                                 ("bill", "billing"), ("billed", "billing"), ("course", "courses"),
                                 ("expire", "expired"), ("role", "roles"), ("browser", "browsers"),
                                 ("invoice", "invoices"), ("policy", "policies")])
def test_stemmer_conflates_variants(a, b):
    assert stem(a) == stem(b)


def test_stopwords_and_product_name_are_removed():
    assert tokenize("How do I get my Solstice account?") == ["account"]
    assert query_terms("What is the?") == {}


def test_rare_terms_outweigh_common_ones(engine):
    # 'password' only occurs in D-01; generic words must not let another doc win.
    top_score, top_chunk = engine.rank("what should I do about my password")[0]
    assert top_chunk.doc_id == "D-01"


# ---------------------------------------------------------------- bug 4: titles
def test_title_tokens_are_indexed_with_double_weight():
    docs = [{"doc_id": "A", "title": "Widget Setup", "body": "Open the panel and click save."},
            {"doc_id": "B", "title": "Other", "body": "The widget appears on the panel."}]
    e = DocsQAEngine(docs, 0.0, 0.0)
    a = next(c for c in e.chunks if c.doc_id == "A")
    assert a.tf[stem("widget")] == 2, "title term should count twice"
    assert e.rank("widget setup")[0][1].doc_id == "A"


# ---------------------------------------------------------------- example questions + routing
QUESTIONS = load_questions(SETTINGS.examples_path)


@pytest.mark.parametrize("q", QUESTIONS, ids=[q["id"] for q in QUESTIONS])
def test_example_questions_route_to_expected_doc(engine, q):
    expected = q["expected_doc_id"] if q["has_expected"] else EXPECTED[q["id"]]
    assert engine.answer(q["question"]).source_doc_id == expected


@pytest.mark.parametrize("qid,doc", [("Q-1", "D-01"), ("Q-2", "D-01"), ("Q-3", "D-03"), ("Q-4", "D-06")])
def test_plan_expectations_for_answerable_questions(engine, qid, doc):
    q = next(x for x in QUESTIONS if x["id"] == qid)
    r = engine.answer(q["question"])
    assert r.answered and r.source_doc_id == doc and r.mode == "extractive"


def test_q5_abstains(engine):
    q = next(x for x in QUESTIONS if x["id"] == "Q-5")
    r = engine.answer(q["question"])
    assert r.answered is False and r.source_doc_id is None and r.answer == ABSTENTION_MESSAGE


# ---------------------------------------------------------------- bug 5: abstention gate
@pytest.mark.parametrize("question", ["", "   ", "how do I?", "what is the", "Tell me about Solstice"])
def test_empty_or_stopword_only_questions_abstain(engine, question):
    r = engine.answer(question)
    assert not r.answered and r.mode == "abstained"


def test_coverage_gate_blocks_near_miss(engine):
    """'export' + 'reports' hit D-03 strongly (BM25 well above threshold) but 'Google Sheets' is
    nowhere in the docs: the coverage half of the gate must refuse."""
    r = engine.answer("Can I export reports directly to Google Sheets?")
    assert not r.answered
    assert r.confidence >= SETTINGS.min_bm25_score
    assert r.coverage < SETTINGS.min_query_coverage


def test_score_gate_blocks_weak_match():
    docs = [{"doc_id": "X", "title": "Alpha", "body": "Alpha beta gamma. " * 20}]
    e = DocsQAEngine(docs, min_bm25_score=50.0, min_query_coverage=0.0)
    r = e.answer("alpha")
    assert not r.answered and "below threshold" in r.abstain_reason


def test_abstention_message_wording():
    assert ABSTENTION_MESSAGE.startswith("I don't have an answer for that in the current documentation")
    assert "Solstice Support" in ABSTENTION_MESSAGE


# ---------------------------------------------------------------- grounded extraction
@pytest.mark.parametrize("q", [q for q in QUESTIONS if q["id"] != "Q-5"], ids=lambda q: q["id"])
def test_answers_are_verbatim_sentences_from_the_source_doc(engine, q):
    r = engine.answer(q["question"])
    doc_sentences = split_sentences(DOC_BY_ID[r.source_doc_id]["body"])
    reconstructed = r.answer
    for s in doc_sentences:
        reconstructed = reconstructed.replace(s, "")
    assert reconstructed.strip() == "", "answer contains text that is not in the source article"


def test_short_doc_is_returned_whole(engine):
    r = engine.answer("Which browsers are supported?")
    assert r.source_doc_id == "D-02" and r.answer == " ".join(split_sentences(DOC_BY_ID["D-02"]["body"]))


# ---------------------------------------------------------------- optional LLM path
def test_llm_requested_without_key_falls_back_to_extractive(engine):
    r = engine.answer("How do I reset my password?", use_llm=True, api_key="")
    assert r.answered and r.mode == "extractive"


class _FakeResp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _fake_urlopen(content, captured):
    def _open(req, timeout=None):
        captured["payload"] = json.loads(req.data.decode())
        return _FakeResp(json.dumps({"choices": [{"message": {"content": content}}]}).encode())
    return _open


def test_llm_synthesis_used_when_key_present(engine, monkeypatch):
    captured = {}
    monkeypatch.setattr(retrieval.urllib.request, "urlopen", _fake_urlopen("Use Forgot password.", captured))
    r = engine.answer("How do I reset my password?", use_llm=True, api_key="sk-test")
    assert r.mode == "llm" and r.answer == "Use Forgot password." and r.source_doc_id == "D-01"
    assert captured["payload"]["temperature"] == 0.0
    assert "ONLY" in captured["payload"]["messages"][0]["content"]
    assert DOC_BY_ID["D-01"]["body"] in captured["payload"]["messages"][1]["content"]


def test_llm_insufficient_context_turns_into_abstention(engine, monkeypatch):
    monkeypatch.setattr(retrieval.urllib.request, "urlopen", _fake_urlopen("INSUFFICIENT_CONTEXT", {}))
    r = engine.answer("How do I reset my password?", use_llm=True, api_key="sk-test")
    assert not r.answered and r.mode == "abstained"


def test_llm_network_error_falls_back(engine, monkeypatch):
    def boom(*a, **k):
        raise retrieval.urllib.error.URLError("offline")
    monkeypatch.setattr(retrieval.urllib.request, "urlopen", boom)
    r = engine.answer("How do I reset my password?", use_llm=True, api_key="sk-test")
    assert r.answered and r.mode == "extractive"


def test_llm_is_never_called_for_gated_questions(engine, monkeypatch):
    def must_not_call(*a, **k):
        raise AssertionError("LLM called for a question that should have been abstained")
    monkeypatch.setattr(retrieval.urllib.request, "urlopen", must_not_call)
    assert not engine.answer("Can I integrate Solstice with Salesforce?", use_llm=True, api_key="sk-test").answered
