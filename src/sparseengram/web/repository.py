"""Application records kept next to the memory: documents, chunks, jobs and chats.

The memory itself (scene engrams, passages, sparse addresses) lives in the
versioned memory store. This SQLite database records how files map to
passages, the state of background jobs and the chat history.

Stage semantics: ``documents.stage`` is the SparseEngram ingestion stage (the
order in which materials arrived). ``documents.time_note`` is the user's
description of the period a document talks about. Neither the upload time nor
the note is ever turned into a scene condition.
"""

import json
import sqlite3
import threading
import time
import uuid
from contextlib import closing
from typing import Any, Dict, Iterable, List, Optional, Sequence

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    family_id TEXT NOT NULL,
    version INTEGER NOT NULL DEFAULT 1,
    replaces_id TEXT,
    title TEXT NOT NULL,
    filename TEXT NOT NULL,
    file_type TEXT NOT NULL,
    size_bytes INTEGER NOT NULL,
    sha256 TEXT NOT NULL,
    status TEXT NOT NULL,
    in_memory INTEGER NOT NULL DEFAULT 0,
    stage INTEGER,
    time_note TEXT,
    chunk_tokens INTEGER NOT NULL,
    page_count INTEGER,
    char_count INTEGER,
    warnings TEXT,
    error TEXT,
    report TEXT,
    uploaded_at REAL NOT NULL,
    ingested_at REAL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    document_id TEXT NOT NULL,
    idx INTEGER NOT NULL,
    passage_id TEXT NOT NULL,
    content TEXT NOT NULL,
    page INTEGER,
    char_start INTEGER,
    char_end INTEGER,
    tokens INTEGER,
    status TEXT NOT NULL DEFAULT 'pending',
    PRIMARY KEY (document_id, idx)
);
CREATE INDEX IF NOT EXISTS chunks_by_passage ON chunks(passage_id);
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    title TEXT NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL DEFAULT 0,
    message TEXT,
    payload TEXT NOT NULL,
    result TEXT,
    error TEXT,
    retry_of TEXT,
    created_at REAL NOT NULL,
    started_at REAL,
    finished_at REAL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    conversation_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    payload TEXT,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_by_conversation ON messages(conversation_id, created_at);
"""

ACTIVE_JOB_STATES = ("queued", "running")
IN_MEMORY_EXCLUDED = ("superseded",)


def new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _loads(value: Optional[str], default=None):
    return json.loads(value) if value else default


class Repository:
    def __init__(self, path: str) -> None:
        self.path = path
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(path, check_same_thread=False, timeout=30)
        self._connection.row_factory = sqlite3.Row
        with self._lock, self._connection:
            self._connection.execute("PRAGMA journal_mode=WAL")
            self._connection.execute("PRAGMA foreign_keys=ON")
            self._connection.executescript(SCHEMA)

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _query(self, sql: str, parameters: Sequence = ()) -> List[sqlite3.Row]:
        with self._lock, closing(self._connection.cursor()) as cursor:
            cursor.execute(sql, parameters)
            return cursor.fetchall()

    def _execute(self, sql: str, parameters: Sequence = ()) -> int:
        with self._lock, self._connection:
            return self._connection.execute(sql, parameters).rowcount

    def _executemany(self, sql: str, rows: Iterable[Sequence]) -> None:
        with self._lock, self._connection:
            self._connection.executemany(sql, rows)

    # ================================================================== documents
    @staticmethod
    def _document(row: sqlite3.Row) -> Dict[str, Any]:
        document = dict(row)
        document["in_memory"] = bool(document["in_memory"])
        document["warnings"] = _loads(document["warnings"], [])
        document["report"] = _loads(document["report"])
        return document

    def create_document(self, **fields) -> Dict[str, Any]:
        now = time.time()
        document_id = fields.pop("id", None) or new_id("doc")
        record = {
            "id": document_id,
            "family_id": fields.pop("family_id", None) or document_id,
            "version": 1,
            "replaces_id": None,
            "status": "parsed",
            "in_memory": 0,
            "stage": None,
            "time_note": None,
            "page_count": None,
            "char_count": None,
            "warnings": None,
            "error": None,
            "report": None,
            "uploaded_at": now,
            "ingested_at": None,
            "updated_at": now,
        }
        record.update(fields)
        if isinstance(record["warnings"], list):
            record["warnings"] = json.dumps(record["warnings"], ensure_ascii=False)
        columns = ", ".join(record)
        placeholders = ", ".join("?" for _ in record)
        self._execute(
            f"INSERT INTO documents ({columns}) VALUES ({placeholders})",
            list(record.values()),
        )
        return self.get_document(document_id)

    def get_document(self, document_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query("SELECT * FROM documents WHERE id = ?", (document_id,))
        return self._document(rows[0]) if rows else None

    def list_documents(self, include_superseded: bool = False) -> List[Dict[str, Any]]:
        sql = (
            "SELECT d.*, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id) AS chunk_count, "
            "(SELECT COUNT(*) FROM chunks c WHERE c.document_id = d.id AND c.status = 'failed') AS failed_chunks "
            "FROM documents d"
        )
        if not include_superseded:
            sql += " WHERE d.status != 'superseded'"
        return [
            self._document(row)
            for row in self._query(sql + " ORDER BY d.uploaded_at DESC")
        ]

    def document_versions(self, family_id: str) -> List[Dict[str, Any]]:
        return [
            self._document(row)
            for row in self._query(
                "SELECT * FROM documents WHERE family_id = ? ORDER BY version DESC",
                (family_id,),
            )
        ]

    def find_by_sha256(self, sha256: str) -> List[Dict[str, Any]]:
        return [
            self._document(row)
            for row in self._query(
                "SELECT * FROM documents WHERE sha256 = ? AND status != 'superseded'",
                (sha256,),
            )
        ]

    def update_document(self, document_id: str, **fields) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        for key in ("report", "warnings"):
            if key in fields and not isinstance(fields[key], (str, type(None))):
                fields[key] = json.dumps(fields[key], ensure_ascii=False)
        if "in_memory" in fields:
            fields["in_memory"] = int(bool(fields["in_memory"]))
        assignments = ", ".join(f"{key} = ?" for key in fields)
        self._execute(
            f"UPDATE documents SET {assignments} WHERE id = ?",
            [*fields.values(), document_id],
        )

    def delete_document(self, document_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM chunks WHERE document_id = ?", (document_id,)
            )
            self._connection.execute(
                "DELETE FROM documents WHERE id = ?", (document_id,)
            )

    # ================================================================== chunks
    def replace_chunks(
        self, document_id: str, chunks: Sequence[Dict[str, Any]]
    ) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM chunks WHERE document_id = ?", (document_id,)
            )
            self._connection.executemany(
                "INSERT INTO chunks (document_id, idx, passage_id, content, page, char_start, char_end, tokens, status) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'pending')",
                [
                    (
                        document_id,
                        c["index"],
                        c["passage_id"],
                        c["content"],
                        c.get("page"),
                        c.get("char_start"),
                        c.get("char_end"),
                        c.get("tokens"),
                    )
                    for c in chunks
                ],
            )

    def chunks(
        self, document_id: str, status: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM chunks WHERE document_id = ?"
        parameters: List[Any] = [document_id]
        if status:
            sql += " AND status = ?"
            parameters.append(status)
        return [dict(row) for row in self._query(sql + " ORDER BY idx", parameters)]

    def set_chunk_status(
        self, document_id: str, passage_ids: Iterable[str], status: str
    ) -> None:
        self._executemany(
            "UPDATE chunks SET status = ? WHERE document_id = ? AND passage_id = ?",
            [(status, document_id, pid) for pid in passage_ids],
        )

    def set_all_chunk_status(self, document_id: str, status: str) -> None:
        self._execute(
            "UPDATE chunks SET status = ? WHERE document_id = ?", (status, document_id)
        )

    def passages_referenced_elsewhere(
        self,
        passage_ids: Iterable[str],
        exclude_document_ids: Iterable[str],
        extra_document_ids: Iterable[str] = (),
    ) -> set:
        """Passages that another in-memory document (or one of ``extra_document_ids``) still uses."""
        passage_ids = list(set(passage_ids))
        exclude = list(set(exclude_document_ids))
        extra = list(set(extra_document_ids))
        referenced = set()
        for start in range(0, len(passage_ids), 500):
            batch = passage_ids[start : start + 500]
            sql = (
                "SELECT DISTINCT c.passage_id FROM chunks c JOIN documents d ON d.id = c.document_id "
                f"WHERE c.passage_id IN ({','.join('?' * len(batch))})"
            )
            parameters = list(batch)
            if exclude:
                sql += f" AND d.id NOT IN ({','.join('?' * len(exclude))})"
                parameters.extend(exclude)
            if extra:
                sql += (
                    f" AND (d.in_memory = 1 OR d.id IN ({','.join('?' * len(extra))}))"
                )
                parameters.extend(extra)
            else:
                sql += " AND d.in_memory = 1"
            referenced.update(row[0] for row in self._query(sql, parameters))
        return referenced

    def sources_for_passages(
        self, passage_ids: Iterable[str]
    ) -> Dict[str, List[Dict[str, Any]]]:
        """Map passages to the in-memory documents and positions they come from."""
        passage_ids = list(set(passage_ids))
        sources: Dict[str, List[Dict[str, Any]]] = {pid: [] for pid in passage_ids}
        for start in range(0, len(passage_ids), 500):
            batch = passage_ids[start : start + 500]
            rows = self._query(
                "SELECT c.passage_id, c.idx, c.page, c.char_start, c.char_end, d.id AS document_id, d.title, d.version, d.stage, d.time_note, d.file_type "
                f"FROM chunks c JOIN documents d ON d.id = c.document_id WHERE c.passage_id IN ({','.join('?' * len(batch))}) AND d.in_memory = 1 "
                "ORDER BY d.uploaded_at",
                batch,
            )
            for row in rows:
                sources[row["passage_id"]].append(
                    {key: row[key] for key in row.keys() if key != "passage_id"}
                )
        return sources

    def in_memory_documents(self) -> List[Dict[str, Any]]:
        return [
            self._document(row)
            for row in self._query(
                "SELECT * FROM documents WHERE in_memory = 1 ORDER BY stage, uploaded_at"
            )
        ]

    # ================================================================== jobs
    @staticmethod
    def _job(row: sqlite3.Row) -> Dict[str, Any]:
        job = dict(row)
        job["payload"] = _loads(job["payload"], {})
        job["result"] = _loads(job["result"])
        return job

    def create_job(
        self,
        kind: str,
        title: str,
        payload: Dict[str, Any],
        retry_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        job_id = new_id("job")
        self._execute(
            "INSERT INTO jobs (id, kind, title, status, progress, message, payload, retry_of, created_at) VALUES (?, ?, ?, 'queued', 0, '実行待ち', ?, ?, ?)",
            (
                job_id,
                kind,
                title,
                json.dumps(payload, ensure_ascii=False),
                retry_of,
                time.time(),
            ),
        )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query("SELECT * FROM jobs WHERE id = ?", (job_id,))
        return self._job(rows[0]) if rows else None

    def list_jobs(
        self, active_only: bool = False, limit: int = 50
    ) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM jobs"
        if active_only:
            sql += f" WHERE status IN ({','.join('?' * len(ACTIVE_JOB_STATES))})"
        sql += " ORDER BY created_at DESC LIMIT ?"
        parameters = [*ACTIVE_JOB_STATES, limit] if active_only else [limit]
        return [self._job(row) for row in self._query(sql, parameters)]

    def queued_jobs(self) -> List[Dict[str, Any]]:
        return [
            self._job(row)
            for row in self._query(
                "SELECT * FROM jobs WHERE status = 'queued' ORDER BY created_at"
            )
        ]

    def update_job(self, job_id: str, **fields) -> None:
        if "result" in fields and not isinstance(fields["result"], (str, type(None))):
            fields["result"] = json.dumps(
                fields["result"], ensure_ascii=False, default=str
            )
        assignments = ", ".join(f"{key} = ?" for key in fields)
        self._execute(
            f"UPDATE jobs SET {assignments} WHERE id = ?", [*fields.values(), job_id]
        )

    def interrupt_running_jobs(self) -> List[Dict[str, Any]]:
        rows = [
            self._job(row)
            for row in self._query("SELECT * FROM jobs WHERE status = 'running'")
        ]
        self._execute(
            "UPDATE jobs SET status = 'interrupted', message = 'アプリ終了時にタスクが未完了でした', finished_at = ? WHERE status = 'running'",
            (time.time(),),
        )
        return rows

    # ================================================================== conversations
    def create_conversation(self, title: str) -> Dict[str, Any]:
        now = time.time()
        conversation_id = new_id("chat")
        self._execute(
            "INSERT INTO conversations (id, title, created_at, updated_at) VALUES (?, ?, ?, ?)",
            (conversation_id, title, now, now),
        )
        return self.get_conversation(conversation_id)

    def get_conversation(self, conversation_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM conversations WHERE id = ?", (conversation_id,)
        )
        return dict(rows[0]) if rows else None

    def list_conversations(self) -> List[Dict[str, Any]]:
        return [
            dict(row)
            for row in self._query(
                "SELECT c.*, (SELECT COUNT(*) FROM messages m WHERE m.conversation_id = c.id AND m.role = 'user') AS questions "
                "FROM conversations c ORDER BY c.updated_at DESC"
            )
        ]

    def rename_conversation(self, conversation_id: str, title: str) -> None:
        self._execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title, time.time(), conversation_id),
        )

    def delete_conversation(self, conversation_id: str) -> None:
        with self._lock, self._connection:
            self._connection.execute(
                "DELETE FROM messages WHERE conversation_id = ?", (conversation_id,)
            )
            self._connection.execute(
                "DELETE FROM conversations WHERE id = ?", (conversation_id,)
            )

    def add_message(
        self,
        conversation_id: str,
        role: str,
        content: str,
        payload: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        message_id = new_id("msg")
        now = time.time()
        with self._lock, self._connection:
            self._connection.execute(
                "INSERT INTO messages (id, conversation_id, role, content, payload, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    message_id,
                    conversation_id,
                    role,
                    content,
                    (
                        json.dumps(payload, ensure_ascii=False, default=str)
                        if payload is not None
                        else None
                    ),
                    now,
                ),
            )
            self._connection.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?",
                (now, conversation_id),
            )
        return self.get_message(message_id)

    def get_message(self, message_id: str) -> Optional[Dict[str, Any]]:
        rows = self._query("SELECT * FROM messages WHERE id = ?", (message_id,))
        if not rows:
            return None
        message = dict(rows[0])
        message["payload"] = _loads(message["payload"])
        return message

    def messages(self, conversation_id: str) -> List[Dict[str, Any]]:
        rows = self._query(
            "SELECT * FROM messages WHERE conversation_id = ? ORDER BY created_at",
            (conversation_id,),
        )
        result = []
        for row in rows:
            message = dict(row)
            message["payload"] = _loads(message["payload"])
            result.append(message)
        return result

    def recent_questions(self, limit: int = 30) -> List[Dict[str, Any]]:
        rows = self._query(
            "SELECT a.id, a.conversation_id, a.created_at, a.payload FROM messages a WHERE a.role = 'assistant' ORDER BY a.created_at DESC LIMIT ?",
            (limit,),
        )
        items = []
        for row in rows:
            payload = _loads(row["payload"], {})
            items.append(
                {
                    "id": row["id"],
                    "conversation_id": row["conversation_id"],
                    "created_at": row["created_at"],
                    "question": payload.get("question"),
                    "mode": payload.get("mode"),
                    "variant": payload.get("variant"),
                }
            )
        return items
