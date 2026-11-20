"""SQLite cache of model responses keyed by every parameter that can change them."""

import hashlib
import json
import os
import sqlite3
import threading
from contextlib import closing
from typing import Any, Dict, Optional, Tuple

CACHE_SCHEMA = 1


class ResponseCache:
    def __init__(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.path = path
        self._lock = threading.Lock()
        self._execute(
            "CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, text TEXT NOT NULL, metadata TEXT NOT NULL)"
        )

    def _execute(self, statement: str, parameters: tuple = ()):
        with self._lock, closing(sqlite3.connect(self.path, timeout=60)) as connection:
            with connection:
                return connection.execute(statement, parameters).fetchone()

    @staticmethod
    def key_for(payload: Dict[str, Any]) -> str:
        serialized = json.dumps(
            {"schema": CACHE_SCHEMA, **payload},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def get(self, key: str) -> Optional[Tuple[str, Dict[str, Any]]]:
        row = self._execute(
            "SELECT text, metadata FROM responses WHERE key = ?", (key,)
        )
        if row is None:
            return None
        return row[0], json.loads(row[1])

    def put(self, key: str, text: str, metadata: Dict[str, Any]) -> None:
        self._execute(
            "INSERT OR REPLACE INTO responses (key, text, metadata) VALUES (?, ?, ?)",
            (key, text, json.dumps(metadata, ensure_ascii=False, default=str)),
        )
