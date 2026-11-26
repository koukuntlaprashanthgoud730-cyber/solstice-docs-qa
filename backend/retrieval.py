"""Retrieval + abstention engine for the Solstice Docs Q&A Assistant.

Replaces starter_kit/docs_qa_utils.py and fixes its five defects:

  1. Silent data loss   `len(text) // 400` windows dropped the tail of every doc and produced
                        ZERO chunks for docs under 400 chars (D-02).  -> sentence chunker that
                        always emits a final window containing the last sentence.
  2. Mid-word slicing   fixed-width character windows cut words in half. -> chunks are built
                        only from whole sentences.
  3. Raw Jaccard        unweighted set overlap with no stopword removal, so "how/do/I/my"
                        dominated scores. -> stopword filtering + light stemming + BM25 (IDF-weighted).
  4. Titles ignored     the most informative text in each article was never indexed.
                        -> title tokens are indexed in every chunk with 2x weight.
  5. No abstention      the top chunk was always returned, however weak.
                        -> dual gate: BM25 >= MIN_BM25_SCORE AND query coverage >= MIN_QUERY_COVERAGE.

Pure standard library so it runs (and is testable) anywhere.
"""
from __future__ import annotations

import json
import logging
import math
import re
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger("solstice.retrieval")

ABSTENTION_MESSAGE = (
    "I don't have an answer for that in the current documentation. "
    "Please reach out to Solstice Support for help."
)

# English function words + question phrasing ("how do I", "can I get") + the product name,
# which appears in nearly every article and so carries no signal for "which doc answers this".
STOPWORDS = frozenset("""
a about above after again against all am an and any are aren as at be because been before being
below between both but by can cannot could couldn did didn do does doesn doing don down during each
few for from further get gets getting got had hadn has hasn have haven having he her here hers herself
him himself his how i if in into is isn it its itself just let me might more most must my myself need
needs no nor not now of off on once only or other our ours ourselves out over own please same shall
she should shouldn so some such than that the their theirs them themselves then there these they this
those through to too under until up us very want wants was wasn way we were weren what when where which
while who whom why will with won would wouldn you your yours yourself yourselves s t ll re ve d m
also able anyone anything someone something thing things tell know
solstice
""".split())

_TOKEN_RE = re.compile(r"[a-z0-9]+")
# Split after . ! ? when followed by whitespace and an uppercase letter / digit / quote / bracket.
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+(?=[\"'(\[A-Z0-9])")


# --------------------------------------------------------------------------- normalisation
def _undouble(w: str) -> str:
    if len(w) >= 4 and w[-1] == w[-2] and w[-1] not in "lsz":
        return w[:-1]
    return w


def stem(word: str) -> str:
    """Lightweight, deterministic suffix stripper (a tiny Porter-style subset).

    It only has to map query and document variants to the SAME key, e.g.
    reset/resetting, export/exports/exporting, bill/billed/billing, course/courses,
    expire/expires/expired. It is not meant to produce dictionary words.
    """
    w = word
    if len(w) <= 3 or w.isdigit():
        return w
    # Step A: plurals
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    # Step B: -ing / -ed (only when a reasonable stem remains)
    if w.endswith("ing") and len(w) >= 6:
        w = _undouble(w[:-3])
    elif w.endswith("ed") and len(w) >= 5:
        w = _undouble(w[:-2])
    # Step C: trailing silent e (course -> cours, so it matches courses -> course -> cours)
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    return w


def tokenize(text: str) -> List[str]:
    """Lowercase -> alphanumeric tokens -> drop stopwords -> stem."""
    return [stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def query_terms(text: str) -> Dict[str, str]:
    """Unique meaningful stems of a query, mapped to the first surface word that produced them."""
    out: Dict[str, str] = {}
    for t in _TOKEN_RE.findall(text.lower()):
        if t in STOPWORDS or len(t) <= 1:
            continue
        out.setdefault(stem(t), t)
    return out


# --------------------------------------------------------------------------- chunking
def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return []
    return [s.strip() for s in _SENTENCE_RE.split(text) if s.strip()]


def chunk_sentences(sentences: Sequence[str], max_sentences: int = 4, overlap: int = 1) -> List[List[str]]:
    """Overlapping windows of whole sentences. Guarantees every sentence lands in >= 1 chunk,
    including the trailing ones, and that a 1-sentence doc still yields one chunk."""
    if max_sentences < 1 or not 0 <= overlap < max_sentences:
        raise ValueError("need max_sentences >= 1 and 0 <= overlap < max_sentences")
    if not sentences:
        return []
    step = max_sentences - overlap
    chunks, start = [], 0
    while True:
        chunks.append(list(sentences[start:start + max_sentences]))
        if start + max_sentences >= len(sentences):
            break
        start += step
    return chunks


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    sentences: List[str]
    tf: Counter = field(default_factory=Counter)
    length: int = 0

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass
class RetrievalResult:
    answered: bool
    answer: str
    source_doc_id: Optional[str]
    source_title: Optional[str]
    confidence: float
    coverage: float
    matched_terms: List[str]
    mode: str
    abstain_reason: Optional[str] = None
    chunk: Optional[Chunk] = None


# --------------------------------------------------------------------------- engine
class DocsQAEngine:
    TITLE_WEIGHT = 2
    K1 = 1.5
    B = 0.75

    def __init__(self, docs: Sequence[dict], min_bm25_score: float = 1.6, min_query_coverage: float = 0.5,
                 max_sentences: int = 4, overlap: int = 1):
        self.min_bm25_score = min_bm25_score
        self.min_query_coverage = min_query_coverage
        self.docs: Dict[str, dict] = {d["doc_id"]: d for d in docs}
        self.chunks: List[Chunk] = []
        for d in docs:
            title_tf = Counter(tokenize(d.get("title", "")))
            for i, sents in enumerate(chunk_sentences(split_sentences(d["body"]), max_sentences, overlap)):
                tf = Counter(tokenize(" ".join(sents)))
                for term, n in title_tf.items():
                    tf[term] += self.TITLE_WEIGHT * n
                self.chunks.append(Chunk(f"{d['doc_id']}#{i}", d["doc_id"], d.get("title", ""), sents, tf,
                                         sum(tf.values())))
        n = len(self.chunks)
        self.avg_len = (sum(c.length for c in self.chunks) / n) if n else 0.0
        df = Counter(term for c in self.chunks for term in c.tf)
        # BM25+ style IDF (always positive)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    # ---- scoring
    def _bm25(self, terms: Sequence[str], c: Chunk) -> float:
        score = 0.0
        norm = self.K1 * (1 - self.B + self.B * (c.length / self.avg_len if self.avg_len else 1))
        for t in terms:
            f = c.tf.get(t, 0)
            if f:
                score += self.idf[t] * f * (self.K1 + 1) / (f + norm)
        return score

    def rank(self, question: str, top_k: int = 3):
        terms = list(query_terms(question))
        scored = [(self._bm25(terms, c), c) for c in self.chunks]
        scored = [s for s in scored if s[0] > 0]
        scored.sort(key=lambda s: s[0], reverse=True)
        return scored[:top_k]

    # ---- answer extraction
    SHORT_DOC_SENTENCES = 3

    def _extract(self, terms: Sequence[str], doc: dict) -> str:
        """Sentence-level grounded extraction from the winning article, returned verbatim.

        - Short articles (<= 3 sentences) are returned whole: they ARE the answer.
        - Otherwise pick the sentence with the most distinct query terms (IDF-weighted, earliest
          wins ties because help articles lead with the main procedure), then append the next
          sentence if it also mentions a query term, so multi-step instructions stay together.
        """
        sentences = split_sentences(doc["body"])
        if len(sentences) <= self.SHORT_DOC_SENTENCES:
            return " ".join(sentences)
        tset = set(terms)

        def hits(s: str) -> set:
            return tset & set(tokenize(s))

        scored = []
        for i, s in enumerate(sentences):
            h = hits(s)
            scored.append(((len(h), sum(self.idf.get(t, 0) for t in h)), i))
        best_key, best_i = max(scored, key=lambda x: (x[0], -x[1]))
        if best_key[0] == 0:  # matched only through the title
            return " ".join(sentences[:2])
        picked = [sentences[best_i]]
        if best_i + 1 < len(sentences) and hits(sentences[best_i + 1]):
            picked.append(sentences[best_i + 1])
        return " ".join(picked)

    # ---- main entry point
    def answer(self, question: str, use_llm: bool = False, api_key: str = "", model: str = "gpt-4o-mini",
               base_url: str = "https://api.openai.com/v1") -> RetrievalResult:
        qterms = query_terms(question)
        if not qterms:
            return self._abstain(question, 0.0, 0.0, [], "no meaningful terms in the question")
        ranked = self.rank(question, top_k=1)
        if not ranked:
            return self._abstain(question, 0.0, 0.0, [], "no document shares any term with the question")
        score, chunk = ranked[0]
        matched = [t for t in qterms if t in chunk.tf]
        coverage = len(matched) / len(qterms)
        surface = [qterms[t] for t in matched]
        if score < self.min_bm25_score:
            return self._abstain(question, score, coverage, surface,
                                 f"BM25 {score:.2f} below threshold {self.min_bm25_score}")
        if coverage < self.min_query_coverage:
            return self._abstain(question, score, coverage, surface,
                                 f"only {coverage:.0%} of the question's key terms appear in the best passage")

        doc = self.docs[chunk.doc_id]
        extractive = self._extract(list(qterms), doc)
        answer, mode = extractive, "extractive"
        if use_llm and api_key:
            llm = synthesize_with_llm(question, doc, api_key, model, base_url)
            if llm is None:
                mode = "extractive"  # API failed -> silently keep the grounded extract
            elif LLM_INSUFFICIENT in llm:
                return self._abstain(question, score, coverage, surface, "LLM judged the passage insufficient")
            else:
                answer, mode = llm, "llm"
        return RetrievalResult(True, answer, chunk.doc_id, chunk.title, round(score, 3), round(coverage, 3),
                               surface, mode, None, chunk)

    @staticmethod
    def _abstain(question, score, coverage, surface, reason) -> RetrievalResult:
        return RetrievalResult(False, ABSTENTION_MESSAGE, None, None, round(score, 3), round(coverage, 3),
                               surface, "abstained", reason, None)


# --------------------------------------------------------------------------- optional LLM
LLM_INSUFFICIENT = "INSUFFICIENT_CONTEXT"
LLM_SYSTEM_PROMPT = (
    "You are the Solstice Learning documentation assistant. Answer the admin's question using ONLY "
    "the documentation article provided. Do not use outside knowledge, do not guess, and do not add "
    "steps, numbers or features that are not written in the article. Answer in at most three short "
    "sentences of plain English. If the article does not fully answer the question, reply with exactly "
    f"{LLM_INSUFFICIENT} and nothing else."
)


def synthesize_with_llm(question: str, doc: dict, api_key: str, model: str = "gpt-4o-mini",
                        base_url: str = "https://api.openai.com/v1", timeout: float = 15.0) -> Optional[str]:
    """Grounded rewrite via the OpenAI Chat Completions API using only urllib.
    Only ever called AFTER the abstention gate passed. Returns None on any failure so the caller
    falls back to the extractive answer."""
    payload = {
        "model": model,
        "temperature": 0.0,
        "messages": [
            {"role": "system", "content": LLM_SYSTEM_PROMPT},
            {"role": "user", "content": f"Article [{doc['doc_id']}] {doc.get('title', '')}:\n{doc['body']}\n\n"
                                        f"Question: {question}"},
        ],
    }
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        text = body["choices"][0]["message"]["content"].strip()
        return text or None
    except (urllib.error.URLError, TimeoutError, KeyError, IndexError, ValueError, OSError) as exc:
        logger.warning("LLM synthesis failed (%s); falling back to extractive answer", exc)
        return None
