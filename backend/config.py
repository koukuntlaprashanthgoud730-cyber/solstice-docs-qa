"""Environment-driven configuration. Every value can be overridden with an env var."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def _float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    mongo_uri: str = field(default_factory=lambda: os.getenv("MONGO_URI", "mongodb://localhost:27017"))
    mongo_db: str = field(default_factory=lambda: os.getenv("MONGO_DB", "solstice_docs_qa"))
    mongo_timeout_ms: int = field(default_factory=lambda: int(os.getenv("MONGO_TIMEOUT_MS", "1500")))
    # Set USE_MONGO=0 to skip the MongoDB probe entirely (tests, demos without Docker).
    use_mongo: bool = field(default_factory=lambda: os.getenv("USE_MONGO", "1") not in ("0", "false", "False"))

    # Abstention gate: BOTH must pass for the assistant to answer.
    min_bm25_score: float = field(default_factory=lambda: _float("MIN_BM25_SCORE", 1.6))
    min_query_coverage: float = field(default_factory=lambda: _float("MIN_QUERY_COVERAGE", 0.5))

    # Optional LLM synthesis (off unless a key is present AND the request asks for it).
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    openai_base_url: str = field(default_factory=lambda: os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"))

    docs_path: Path = field(default_factory=lambda: Path(os.getenv("DOCS_PATH", PROJECT_ROOT / "data" / "docs.json")))
    examples_path: Path = field(
        default_factory=lambda: Path(os.getenv("EXAMPLES_PATH", PROJECT_ROOT / "data" / "example_questions.json"))
    )
    # JSON file the in-memory fallback persists query logs to. Empty string = memory only.
    fallback_log_path: str = field(
        default_factory=lambda: os.getenv("FALLBACK_LOG_PATH", str(PROJECT_ROOT / "data" / "query_logs.local.json"))
    )
    frontend_dir: Path = PROJECT_ROOT / "frontend"

    @property
    def llm_available(self) -> bool:
        return bool(self.openai_api_key)


def get_settings() -> Settings:
    """Fresh settings each call so tests can monkeypatch env vars."""
    return Settings()
