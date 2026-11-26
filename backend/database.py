"""DocsRepository: MongoDB when reachable, otherwise an in-memory store backed by a JSON file.

Collections (MongoDB):
  docs        {doc_id (unique), title, body}
  query_logs  {question, answered, source_doc_id, confidence, coverage, mode, abstain_reason, timestamp}

The fallback is automatic: if pymongo is not installed, or the server does not answer a ping
within MONGO_TIMEOUT_MS, the app logs a warning and keeps working with identical behaviour.
If MongoDB dies mid-run, the repository switches to the fallback on the first failed write.
"""
from __future__ import annotations

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger("solstice.database")

MODE_MONGO = "mongodb"
MODE_FALLBACK = "in-memory-fallback"


class DocsRepository:
    def __init__(self, mongo_uri: str = "", mongo_db: str = "solstice_docs_qa", timeout_ms: int = 1500,
                 use_mongo: bool = True, fallback_log_path: Optional[str] = None):
        self._lock = threading.Lock()
        self._docs: Dict[str, dict] = {}
        self._logs: List[dict] = []
        self._log_path = Path(fallback_log_path) if fallback_log_path else None
        self._db = None
        self.mode = MODE_FALLBACK
        if use_mongo and mongo_uri:
            self._try_connect(mongo_uri, mongo_db, timeout_ms)
        if self.mode == MODE_FALLBACK:
            self._load_fallback_logs()

    # ------------------------------------------------------------------ connection
    def _try_connect(self, uri: str, db_name: str, timeout_ms: int) -> None:
        try:
            from pymongo import ASCENDING, MongoClient  # imported lazily: optional at runtime
        except ImportError:
            logger.warning("pymongo not installed -> using %s storage", MODE_FALLBACK)
            return
        try:
            client = MongoClient(uri, serverSelectionTimeoutMS=timeout_ms, connectTimeoutMS=timeout_ms)
            client.admin.command("ping")
            db = client[db_name]
            db.docs.create_index([("doc_id", ASCENDING)], unique=True)
            db.query_logs.create_index([("timestamp", ASCENDING)])
            self._db = db
            self.mode = MODE_MONGO
            logger.info("Connected to MongoDB at %s (db=%s)", uri, db_name)
        except Exception as exc:  # ServerSelectionTimeoutError, auth errors, DNS, ...
            logger.warning("MongoDB not reachable at %s (%s) -> using %s storage",
                           uri, type(exc).__name__, MODE_FALLBACK)

    def _degrade(self, exc: Exception) -> None:
        logger.warning("MongoDB operation failed (%s) -> switching to %s", type(exc).__name__, MODE_FALLBACK)
        try:
            self._docs = {d["doc_id"]: d for d in self._db.docs.find({}, {"_id": 0})}
        except Exception:
            pass
        self._db = None
        self.mode = MODE_FALLBACK
        self._load_fallback_logs()

    # ------------------------------------------------------------------ fallback persistence
    def _load_fallback_logs(self) -> None:
        if self._log_path and self._log_path.exists():
            try:
                self._logs = json.loads(self._log_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                logger.warning("Could not read %s; starting with an empty query log", self._log_path)
                self._logs = []

    def _persist_fallback_logs(self) -> None:
        if not self._log_path:
            return
        try:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_path.write_text(json.dumps(self._logs[-5000:], indent=1), encoding="utf-8")
        except OSError as exc:
            logger.warning("Could not persist query log to %s (%s)", self._log_path, exc)

    # ------------------------------------------------------------------ docs
    def upsert_docs(self, docs: List[dict]) -> None:
        if self._db is not None:
            try:
                for d in docs:
                    self._db.docs.replace_one({"doc_id": d["doc_id"]}, dict(d), upsert=True)
                return
            except Exception as exc:
                self._degrade(exc)
        with self._lock:
            for d in docs:
                self._docs[d["doc_id"]] = dict(d)

    def list_docs(self) -> List[dict]:
        if self._db is not None:
            try:
                return list(self._db.docs.find({}, {"_id": 0}).sort("doc_id", 1))
            except Exception as exc:
                self._degrade(exc)
        return [self._docs[k] for k in sorted(self._docs)]

    def count_docs(self) -> int:
        return len(self.list_docs())

    # ------------------------------------------------------------------ query logs
    def log_query(self, entry: Dict[str, Any]) -> None:
        if self._db is not None:
            try:
                self._db.query_logs.insert_one(dict(entry))
                return
            except Exception as exc:
                self._degrade(exc)
        with self._lock:
            self._logs.append(dict(entry))
            self._persist_fallback_logs()

    def list_logs(self, limit: int = 5000) -> List[dict]:
        if self._db is not None:
            try:
                cur = self._db.query_logs.find({}, {"_id": 0}).sort("timestamp", -1).limit(limit)
                return list(reversed(list(cur)))
            except Exception as exc:
                self._degrade(exc)
        return list(self._logs[-limit:])
