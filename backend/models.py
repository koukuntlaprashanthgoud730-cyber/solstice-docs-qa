"""Pydantic request/response schemas (Python 3.9 compatible: typing.Optional/List)."""
from typing import List, Optional

from pydantic import BaseModel, Field


class Document(BaseModel):
    doc_id: str
    title: str
    body: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=1000)
    use_llm: bool = False


class AskResponse(BaseModel):
    question: str
    answered: bool
    answer: str
    source_doc_id: Optional[str] = None
    source_title: Optional[str] = None
    confidence: float = 0.0           # BM25 score of the best chunk
    coverage: float = 0.0             # share of meaningful query terms found in that chunk
    matched_terms: List[str] = []
    mode: str = "extractive"          # extractive | llm | abstained
    abstain_reason: Optional[str] = None


class QueryLog(BaseModel):
    question: str
    answered: bool
    source_doc_id: Optional[str] = None
    confidence: float = 0.0
    coverage: float = 0.0
    mode: str
    abstain_reason: Optional[str] = None
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    storage: str                      # "mongodb" | "in-memory-fallback"
    doc_count: int
    chunk_count: int
    llm_available: bool
    min_bm25_score: float
    min_query_coverage: float


class UnansweredQuestion(BaseModel):
    question: str
    count: int
    last_asked: str


class GapsResponse(BaseModel):
    total_queries: int
    answered: int
    abstained: int
    deflection_rate: float            # answered / total (0..1)
    top_unanswered: List[UnansweredQuestion]
    recent_abstained: List[QueryLog]
