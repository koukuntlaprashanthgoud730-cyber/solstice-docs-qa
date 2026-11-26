"""FastAPI entry point.   Run:  uvicorn backend.main:app --reload   (from the project root)"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import List, Optional

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from backend.config import get_settings
from backend.models import AskRequest, AskResponse, Document, GapsResponse, HealthResponse
from backend.service import AssistantService

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

_service: Optional[AssistantService] = None


def get_service() -> AssistantService:
    """Lazily built so the app also works when lifespan events are not run."""
    global _service
    if _service is None:
        _service = AssistantService()
    return _service


@asynccontextmanager
async def lifespan(_app: FastAPI):
    svc = get_service()  # connects storage, seeds docs, builds the BM25 index
    logging.getLogger("solstice").info("Ready: storage=%s docs=%d chunks=%d", svc.repo.mode,
                                       len(svc.engine.docs), len(svc.engine.chunks))
    yield


app = FastAPI(title="Solstice Learning - Docs Q&A Assistant", version="1.0.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

_frontend = get_settings().frontend_dir
app.mount("/static", StaticFiles(directory=str(_frontend)), name="static")


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    return FileResponse(str(_frontend / "index.html"))


@app.get("/api/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return get_service().health()


@app.get("/api/docs", response_model=List[Document])
def list_docs():
    return get_service().docs()


@app.get("/api/examples")
def examples():
    return get_service().examples()


@app.post("/api/ask", response_model=AskResponse)
def ask(req: AskRequest) -> AskResponse:
    return get_service().ask(req.question, use_llm=req.use_llm)


@app.get("/api/analytics/gaps", response_model=GapsResponse)
def gaps() -> GapsResponse:
    return get_service().gaps()
