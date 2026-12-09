"""Application service for SparseEngram Studio.

One service owns one memory, one remote chat-model client and one local
semantic encoder:

* Questions are answered by a read-only :class:`SparseEngram` opened on the
  current committed memory version, so they never wait for ingestion.
* Every change to memory runs as a background job. A job copies the current
  version, applies ``ingest`` / ``withdraw`` / ``rebuild_address_index`` to the
  copy, reopens and verifies it, commits it, and only then switches readers to
  it. A failed, cancelled or interrupted job leaves the previous version in
  place.
* Document records map files to passages, so a passage shared by several
  documents is withdrawn only when its last in-memory document is removed.
"""

import os
import shutil
import threading
import time
import uuid
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, replace
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from .. import __version__
from ..ablation import RETRIEVAL_VARIANTS
from ..config import ENCODER_DEVICES, ENCODER_PRECISIONS, EngramConfig
from ..data_types import Chunk, RecallResult
from ..encoders import ManagedEncoder
from ..encoders.local_runtime import gpu_info
from ..extraction import SceneEngramExtractor
from ..llm import build_llm
from ..llm.base import BaseLLM, LLMResponse
from ..memory.memory_fabric import DualLayerMemoryFabric
from ..memory.snapshots import MemoryVersion, VersionedMemoryStore
from ..prompts import PromptLibrary
from ..SparseEngram import SparseEngram
from ..utils.json_utils import extract_json_object
from ..utils.logging_utils import get_logger
from ..utils.state import MemoryConsistencyError
from ..utils.text import normalize_text
from .documents import (
    DocumentFiles,
    DocumentParseError,
    parse_document,
    plan_chunks,
    preview_text,
    sha256_of,
)
from .jobs import JobContext, JobManager
from .repository import Repository
from .settings import (
    ENCODER_PROVIDER_CHOICES,
    SecretStore,
    StudioSettings,
    load_settings,
    save_settings,
)

logger = get_logger(__name__)

TRANSIENT_DOCUMENT_STATES = ("queued", "ingesting", "withdrawing", "replacing")
SAMPLE_PASSAGE = (
    "Connection test\nIn 2024, Zhang San was responsible for Project Atlas. "
    "In 2025 he was no longer responsible for it, and Li Si took over the project."
)
INGEST_PHASES = {
    "passages": (0.03, 0.12, "原文チャンクをエンコードしています"),
    "extraction": (0.12, 0.85, "文脈を含む記憶痕跡を抽出しています"),
    "engrams": (0.85, 0.90, "記憶痕跡をエンコードしています"),
    "addresses": (0.90, 0.93, "疎アドレスを登録しています"),
    "saving": (0.93, 0.95, "メモリを保存しています"),
}


# ====================================================================== errors
class StudioError(Exception):
    status_code = 400


class NotFoundError(StudioError):
    status_code = 404


class ConflictError(StudioError):
    status_code = 409


class UnavailableError(StudioError):
    status_code = 503


class LLMUnavailable(RuntimeError):
    """The remote chat model is not configured or could not be created."""


# ====================================================================== remote model client
def _empty_usage() -> Dict[str, int]:
    return {"calls": 0, "cache_hits": 0, "prompt_tokens": 0, "completion_tokens": 0}


class UsageTracker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.by_purpose: Dict[str, Dict[str, int]] = {}

    def record(self, purpose: str, response: LLMResponse) -> None:
        with self._lock:
            entry = self.by_purpose.setdefault(purpose, _empty_usage())
            entry["calls"] += 1
            entry["cache_hits"] += int(response.cache_hit)
            entry["prompt_tokens"] += int(
                response.metadata.get("prompt_tokens", 0) or 0
            )
            entry["completion_tokens"] += int(
                response.metadata.get("completion_tokens", 0) or 0
            )

    def summary(self) -> Dict[str, Any]:
        with self._lock:
            by_purpose = {
                purpose: dict(values) for purpose, values in self.by_purpose.items()
            }
        total = _empty_usage()
        for values in by_purpose.values():
            for key in total:
                total[key] += values[key]
        return {
            "by_purpose": by_purpose,
            "total": total,
            "remote_calls": total["calls"] - total["cache_hits"],
        }


class RemoteLLM(BaseLLM):
    """Switchable remote chat model.

    The inner client can be replaced when settings change. Calls made by the
    current thread inside :meth:`track` are counted separately, so each answer
    can report exactly which model calls it caused; extraction calls (which
    run on worker threads) are counted by :meth:`track_extraction`.
    """

    def __init__(self) -> None:
        super().__init__()
        self._inner: Optional[BaseLLM] = None
        self.reason = "未設定"
        self._local = threading.local()
        self._extraction_tracker: Optional[UsageTracker] = None
        self._swap_lock = threading.Lock()

    def configure(self, inner: Optional[BaseLLM], reason: Optional[str] = None) -> None:
        with self._swap_lock:
            previous, self._inner = self._inner, inner
            self.reason = reason or ("" if inner is not None else "未設定")
        if previous is not None and previous is not inner:
            try:
                previous.close()
            except Exception as exc:
                logger.debug("Ignoring close error: %s", exc)

    @property
    def available(self) -> bool:
        return self._inner is not None

    def identity(self) -> Dict[str, Any]:
        inner = self._inner
        return inner.identity() if inner is not None else {"class": "unconfigured"}

    def _generate(self, messages, *, purpose, max_tokens, json_mode) -> LLMResponse:
        inner = self._inner
        if inner is None:
            raise LLMUnavailable(f"リモートの大規模言語モデルを利用できません：{self.reason}")
        response = inner.generate(
            messages, purpose=purpose, max_tokens=max_tokens, json_mode=json_mode
        )
        tracker = getattr(self._local, "tracker", None)
        if tracker is not None:
            tracker.record(purpose, response)
        if (
            self._extraction_tracker is not None
            and purpose == "scene_engram_extraction"
        ):
            self._extraction_tracker.record(purpose, response)
        return response

    @contextmanager
    def track(self):
        tracker = UsageTracker()
        previous = getattr(self._local, "tracker", None)
        self._local.tracker = tracker
        try:
            yield tracker
        finally:
            self._local.tracker = previous

    @contextmanager
    def track_extraction(self):
        tracker = UsageTracker()
        self._extraction_tracker = tracker
        try:
            yield tracker
        finally:
            self._extraction_tracker = None

    def close(self) -> None:
        self.configure(None, "無効")


# ====================================================================== service
class StudioService:
    def __init__(
        self,
        data_dir: str,
        llm_factory: Optional[Callable[[EngramConfig, Optional[str]], BaseLLM]] = None,
        encoder_factory: Optional[Callable[[EngramConfig], Any]] = None,
        auto_start: bool = True,
        keep_versions: int = 3,
    ) -> None:
        self.data_dir = os.path.abspath(data_dir)
        os.makedirs(self.data_dir, exist_ok=True)
        self.settings_path = os.path.join(self.data_dir, "settings.json")
        first_run = not os.path.exists(self.settings_path)
        self.settings = load_settings(self.settings_path)
        if first_run:
            save_settings(self.settings_path, self.settings)
        self.secrets = SecretStore(os.path.join(self.data_dir, "secrets.json"))
        self.repo = Repository(os.path.join(self.data_dir, "studio.db"))
        self.files = DocumentFiles(os.path.join(self.data_dir, "files"))
        self.store = VersionedMemoryStore(
            os.path.join(self.data_dir, "memory"), keep_versions=keep_versions
        )
        self.prompts = PromptLibrary()
        self._llm_factory = llm_factory or self._default_llm_factory
        self._encoder_factory = encoder_factory
        self.llm = RemoteLLM()
        self._configure_llm()
        self.encoder = ManagedEncoder(self.engram_config(), factory=encoder_factory)

        self._reader: Optional[SparseEngram] = None
        self.memory_error: Optional[str] = None
        self._reader_lock = threading.RLock()
        self._write_lock = threading.Lock()
        self._query_lock = threading.Lock()
        self.started_at = time.time()
        self.notices: List[str] = list(self.store.recovery_notes)

        self.jobs = JobManager(
            self.repo,
            {
                "load_encoder": self._job_load_encoder,
                "ingest": self._job_ingest,
                "withdraw": self._job_withdraw,
                "replace": self._job_replace,
                "rebuild_index": self._job_rebuild_index,
                "reencode": self._job_reencode,
            },
        )
        self._prepare_memory()
        self._reconcile_documents()
        self._started = False
        if auto_start:
            self.start()

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self.jobs.start()
        for job in self.jobs.recovered:
            self.notices.append(
                f"タスク「{job['title']}」は前回の終了時に完了していませんでした。メモリは直前の完全なバージョンを維持しています。タスク一覧から再試行できます。"
            )
        self.request_encoder_load()

    def close(self) -> None:
        self.jobs.stop()
        self.llm.close()
        self.encoder.close()
        self.repo.close()

    # ================================================================== configuration
    def engram_config(self, settings: Optional[StudioSettings] = None) -> EngramConfig:
        try:
            return (settings or self.settings).to_engram_config(self.data_dir)
        except ValueError as exc:
            raise StudioError(f"設定が無効です：{exc}") from exc

    def _api_key(
        self, settings: Optional[StudioSettings] = None
    ) -> Tuple[Optional[str], Optional[str]]:
        stored = self.secrets.get("llm_api_key")
        if stored:
            return stored, "browser"
        variable = (settings or self.settings).llm.api_key_env or "OPENAI_API_KEY"
        value = os.getenv(variable)
        return (value, f"env:{variable}") if value else (None, None)

    def _default_llm_factory(
        self, config: EngramConfig, api_key: Optional[str]
    ) -> BaseLLM:
        return build_llm(
            config, api_key=api_key, cache_dir=os.path.join(self.data_dir, "llm_cache")
        )

    def _configure_llm(self) -> None:
        key, _ = self._api_key()
        try:
            inner = self._llm_factory(self.engram_config(), key)
        except Exception as exc:
            self.llm.configure(None, reason=f"{type(exc).__name__}: {exc}")
        else:
            self.llm.configure(inner)

    def public_settings(self) -> Dict[str, Any]:
        payload = self.settings.to_dict()
        _, source = self._api_key()
        payload["llm"]["api_key_set"] = source is not None
        payload["llm"]["api_key_source"] = source
        payload["choices"] = {
            "encoder_providers": list(ENCODER_PROVIDER_CHOICES),
            "devices": list(ENCODER_DEVICES),
            "precisions": list(ENCODER_PRECISIONS),
            "variants": list(RETRIEVAL_VARIANTS),
            "cue_preparation": ["llm", "rule"],
        }
        payload["memory_empty"] = self._memory_empty()
        return payload

    def update_settings(
        self,
        section: str,
        values: Dict[str, Any],
        api_key: Optional[str] = None,
        clear_api_key: bool = False,
    ) -> Dict[str, Any]:
        if section == "address":
            raise ConflictError("疎アドレスの設定を変更するには、インデックスの再構築が必要です。「アドレスインデックスを再構築」を使用してください。")
        try:
            updated = self.settings.with_section(section, values)
        except (TypeError, ValueError) as exc:
            raise StudioError(str(exc)) from exc
        config = self.engram_config(updated)

        if section == "encoder":
            identity_changed = (
                self.settings.encoder.identity_key() != updated.encoder.identity_key()
            )
            if identity_changed and not self._memory_empty():
                raise ConflictError(
                    "エンコーダーモデルを変更するとベクトル空間が変わるため、すべてのメモリを再エンコードする必要があります。新しいエンコーダーでメモリを再構築してください。"
                )
            self._save_settings(updated)
            replacement = ManagedEncoder(config, factory=self._encoder_factory)
            previous, self.encoder = self.encoder, replacement
            if identity_changed:
                self._create_empty_version("新しいエンコーダーで空のメモリを初期化")
                self._open_reader()
            else:
                with self._reader_lock:
                    if self._reader is not None:
                        self._reader.encoder = replacement
            previous.close()
            self.request_encoder_load()
        elif section == "llm":
            if clear_api_key:
                self.secrets.set("llm_api_key", None)
            elif api_key:
                self.secrets.set("llm_api_key", api_key.strip())
            self._save_settings(updated)
            self._configure_llm()
        elif section == "retrieval":
            self._save_settings(updated)
            with self._reader_lock:
                if self._reader is not None:
                    self._reader.config = replace(
                        self._reader.config, **asdict(updated.retrieval)
                    )
        else:
            self._save_settings(updated)
        return self.public_settings()

    def _save_settings(self, settings: StudioSettings) -> None:
        self.settings = settings
        save_settings(self.settings_path, settings)

    # ================================================================== memory versions and readers
    def _open_engram(
        self,
        path: str,
        read_only: bool,
        config: Optional[EngramConfig] = None,
        encoder=None,
    ) -> SparseEngram:
        return SparseEngram(
            config or self.engram_config(),
            llm=self.llm,
            encoder=encoder or self.encoder,
            memory_dir=path,
            read_only=read_only,
        )

    def _create_empty_version(
        self, label: str, config: Optional[EngramConfig] = None, encoder=None
    ) -> MemoryVersion:
        with self._write_lock:
            version = self.store.begin(from_current=False)
            try:
                engram = self._open_engram(
                    version.path, read_only=False, config=config, encoder=encoder
                )
                engram.fabric.save()
                engram.sdm.save()
                return self.store.commit(
                    version, label, {"counts": {"engrams": 0, "passages": 0}}
                )
            except BaseException:
                self.store.abort(version)
                raise

    @staticmethod
    def _version_is_empty(version: MemoryVersion) -> bool:
        fabric = DualLayerMemoryFabric(os.path.join(version.path, "fabric"))
        return len(fabric.context) == 0 and len(fabric.evidence) == 0

    def _prepare_memory(self) -> None:
        if self.store.current() is None:
            self._create_empty_version("メモリを初期化")
        self._open_reader()

    def _open_reader(self) -> None:
        current = self.store.current()
        try:
            reader = self._open_engram(current.path, read_only=True)
        except MemoryConsistencyError as exc:
            if self._version_is_empty(current):
                self._create_empty_version("現在の設定で空のメモリを再初期化")
                reader = self._open_engram(self.store.current().path, read_only=True)
            else:
                with self._reader_lock:
                    self._reader = None
                    self.memory_error = f"現在の設定が保存済みのメモリと一致していません：{exc}"
                return
        self._swap_reader(reader)

    def _swap_reader(self, reader: SparseEngram) -> None:
        with self._reader_lock:
            self._reader = reader
            self.memory_error = None

    def _reader_or_raise(self) -> SparseEngram:
        with self._reader_lock:
            reader = self._reader
        if reader is None:
            raise UnavailableError(self.memory_error or "メモリの準備がまだできていません。")
        return reader

    def _memory_empty(self) -> bool:
        with self._reader_lock:
            reader = self._reader
        if reader is None:
            current = self.store.current()
            return current is None or self._version_is_empty(current)
        return len(reader.fabric.context) == 0 and len(reader.fabric.evidence) == 0

    @staticmethod
    def _counts(engram: SparseEngram) -> Dict[str, int]:
        stats = engram.fabric.stats()
        return {
            "engrams": stats["engrams"],
            "passages": stats["passages"],
            "evidence_links": stats["evidence_links"],
            "stored_associations": engram.sdm.stored_associations(),
            "latest_stage": stats["latest_stage"],
        }

    def _write_version(
        self,
        context: JobContext,
        label: str,
        operation: Callable[[SparseEngram], Tuple[Any, Dict[str, Any]]],
        writer_config: Optional[EngramConfig] = None,
        reader_config: Optional[EngramConfig] = None,
        encoder=None,
        from_current: bool = True,
        prepare: Optional[Callable[[str], None]] = None,
    ) -> Tuple[Any, Dict[str, Any]]:
        """Apply ``operation`` to a copy of memory, verify it, commit it and switch readers."""
        with self._write_lock:
            version = self.store.begin(from_current=from_current)
            try:
                if prepare is not None:
                    prepare(version.path)
                engram = self._open_engram(version.path, False, writer_config, encoder)
                result, details = operation(engram)
                context.progress(0.97, "メモリの新しいバージョンを検証しています")
                reader = self._open_engram(
                    version.path, True, reader_config or writer_config, encoder
                )
                expected, actual = self._counts(engram), self._counts(reader)
                if expected != actual:
                    raise RuntimeError(
                        f"新しいバージョンの検証に失敗しました。書き込み後：{expected}、再読み込み後：{actual}"
                    )
                details = {**details, "job_id": context.job_id, "counts": actual}
                self.store.commit(version, label, details)
            except BaseException:
                self.store.abort(version)
                raise
        self._swap_reader(reader)
        return result, details

    # ================================================================== document state
    def _document(self, document_id: str) -> Dict[str, Any]:
        document = self.repo.get_document(document_id)
        if document is None:
            raise NotFoundError("資料が見つかりません。")
        return document

    def _stable_status(self, document: Dict[str, Any]) -> str:
        if not document["in_memory"]:
            return "parsed"
        chunks = self.repo.chunks(document["id"])
        failed = sum(1 for chunk in chunks if chunk["status"] == "failed")
        if failed == 0:
            return "ready"
        return "failed" if failed == len(chunks) else "partial"

    def _apply_document_updates(self, updates: Dict[str, Dict[str, Any]]) -> None:
        """Record the outcome of a committed job (also replayed after a restart)."""
        for document_id, update in updates.items():
            document = self.repo.get_document(document_id)
            if document is None:
                continue
            action = update["action"]
            if action == "deleted":
                self.repo.delete_document(document_id)
                self.files.delete(document_id)
            elif action == "superseded":
                self.repo.update_document(
                    document_id, status="superseded", in_memory=False, error=None
                )
            elif action == "ingested":
                failed = set(update.get("failed", []))
                self.repo.set_chunk_status(
                    document_id,
                    [pid for pid in update.get("passages", []) if pid not in failed],
                    "ok",
                )
                self.repo.set_chunk_status(document_id, failed, "failed")
                self.repo.update_document(
                    document_id,
                    in_memory=True,
                    stage=update.get("stage"),
                    ingested_at=time.time(),
                    report=update.get("report"),
                    error=None,
                )
                document = self.repo.get_document(document_id)
                self.repo.update_document(
                    document_id, status=self._stable_status(document)
                )

    def _reconcile_documents(self) -> None:
        """Bring document records in line with the committed memory after a restart."""
        current = self.store.current()
        committed = (
            (current.commit.get("details") or {}).get("document_updates", {})
            if current
            else {}
        )
        queued_documents = set()
        for job in self.repo.queued_jobs():
            payload = job["payload"]
            queued_documents.update(payload.get("document_ids", []))
            queued_documents.update(
                value
                for key, value in payload.items()
                if key in ("document_id", "old_id", "new_id")
            )
        for document in self.repo.list_documents(include_superseded=True):
            if document["status"] not in TRANSIENT_DOCUMENT_STATES:
                continue
            if document["id"] in committed:
                self._apply_document_updates(
                    {document["id"]: committed[document["id"]]}
                )
            elif document["id"] not in queued_documents:
                self.repo.update_document(
                    document["id"],
                    status=self._stable_status(document),
                    error="前回の操作は中断されました。メモリは直前の完全なバージョンを維持しています。",
                )

    def _restore_documents(self, document_ids: Iterable[str], error: str) -> None:
        for document_id in document_ids:
            document = self.repo.get_document(document_id)
            if document is not None:
                self.repo.update_document(
                    document_id, status=self._stable_status(document), error=error
                )

    @staticmethod
    def _require_idle(document: Dict[str, Any]) -> None:
        if document["status"] in TRANSIENT_DOCUMENT_STATES:
            raise ConflictError("この資料は処理中です。現在のタスクが完了するまでお待ちください。")

    # ================================================================== documents API
    def list_documents(self, include_superseded: bool = False) -> List[Dict[str, Any]]:
        return self.repo.list_documents(include_superseded=include_superseded)

    def document_detail(self, document_id: str) -> Dict[str, Any]:
        document = self._document(document_id)
        document["chunks"] = self.repo.chunks(document_id)
        document["versions"] = self.repo.document_versions(document["family_id"])
        return document

    def document_preview(self, document_id: str) -> Dict[str, Any]:
        document = self._document(document_id)
        try:
            parsed = parse_document(
                document["filename"], self.files.read(document_id, document["filename"])
            )
        except (OSError, DocumentParseError) as exc:
            raise StudioError(f"元のファイルを読み込めません：{exc}") from exc
        text, truncated = preview_text(parsed)
        return {
            "text": text,
            "truncated": truncated,
            "warnings": parsed.warnings,
            "page_count": parsed.page_count,
        }

    def _chunk_tokens(self, value: Optional[int]) -> int:
        return int(value or self.settings.ingestion.chunk_tokens)

    def upload_documents(
        self,
        files: Sequence[Tuple[str, bytes]],
        stage: Optional[int] = None,
        time_note: Optional[str] = None,
        chunk_tokens: Optional[int] = None,
        auto_ingest: bool = False,
    ) -> Dict[str, Any]:
        created, errors = [], []
        for filename, data in files:
            try:
                created.append(
                    self._create_document(
                        filename, data, time_note, self._chunk_tokens(chunk_tokens)
                    )
                )
            except (DocumentParseError, StudioError) as exc:
                errors.append({"filename": filename, "error": str(exc)})
        job = None
        if auto_ingest and created:
            job = self.ingest_documents([document["id"] for document in created], stage)
        return {"documents": created, "errors": errors, "job": job}

    def _create_document(
        self,
        filename: str,
        data: bytes,
        time_note: Optional[str],
        chunk_tokens: int,
        family: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        parsed = parse_document(filename, data)
        digest = sha256_of(data)
        duplicates = [
            document
            for document in self.repo.find_by_sha256(digest)
            if family is None or document["family_id"] != family["family_id"]
        ]
        if duplicates:
            raise StudioError(f"同じファイルがすでに存在します：{duplicates[0]['title']}")
        title = (
            family["title"]
            if family
            else os.path.splitext(os.path.basename(filename))[0]
        )
        chunks = plan_chunks(
            title, parsed, chunk_tokens, self.settings.ingestion.include_title
        )
        document = self.repo.create_document(
            title=title,
            filename=os.path.basename(filename),
            file_type=parsed.file_type,
            size_bytes=len(data),
            sha256=digest,
            time_note=(time_note or "").strip() or None,
            chunk_tokens=chunk_tokens,
            page_count=parsed.page_count,
            char_count=parsed.char_count,
            warnings=parsed.warnings,
            family_id=family["family_id"] if family else None,
            version=family["version"] + 1 if family else 1,
            replaces_id=family["id"] if family else None,
        )
        self.files.save(document["id"], document["filename"], data)
        self.repo.replace_chunks(document["id"], [chunk.to_dict() for chunk in chunks])
        return self.repo.get_document(document["id"])

    def rechunk_document(self, document_id: str, chunk_tokens: int) -> Dict[str, Any]:
        document = self._document(document_id)
        if document["in_memory"] or document["status"] != "parsed":
            raise ConflictError("分割サイズを変更できるのは、まだメモリに登録していない資料のみです。")
        parsed = parse_document(
            document["filename"], self.files.read(document_id, document["filename"])
        )
        chunks = plan_chunks(
            document["title"],
            parsed,
            chunk_tokens,
            self.settings.ingestion.include_title,
        )
        self.repo.replace_chunks(document_id, [chunk.to_dict() for chunk in chunks])
        self.repo.update_document(document_id, chunk_tokens=int(chunk_tokens))
        return self.document_detail(document_id)

    def update_document_note(
        self, document_id: str, time_note: Optional[str]
    ) -> Dict[str, Any]:
        self._document(document_id)
        self.repo.update_document(
            document_id, time_note=(time_note or "").strip() or None
        )
        return self.repo.get_document(document_id)

    def ingest_documents(
        self, document_ids: Sequence[str], stage: Optional[int] = None
    ) -> Dict[str, Any]:
        documents = [
            self._document(document_id) for document_id in dict.fromkeys(document_ids)
        ]
        for document in documents:
            self._require_idle(document)
            if document["in_memory"]:
                raise ConflictError(
                    f"「{document['title']}」は登録済みです。内容を更新する場合は、新しいバージョンに差し替えてください。"
                )
        if stage is not None and int(stage) < 1:
            raise StudioError("登録ステージは1以上の整数で指定してください。")
        for document in documents:
            self.repo.update_document(document["id"], status="queued", error=None)
        titles = "、".join(document["title"] for document in documents[:3]) + (
            " ほか" if len(documents) > 3 else ""
        )
        return self.jobs.submit(
            "ingest",
            {
                "document_ids": [d["id"] for d in documents],
                "stage": stage,
                "mode": "all",
            },
            f"メモリに登録：{titles}",
        )

    def retry_document(self, document_id: str) -> Dict[str, Any]:
        document = self._document(document_id)
        self._require_idle(document)
        if not document["in_memory"]:
            return self.ingest_documents([document_id], document["stage"])
        if not self.repo.chunks(document_id, status="failed"):
            raise ConflictError("この資料に処理が失敗したチャンクはありません。")
        self.repo.update_document(document_id, status="queued", error=None)
        return self.jobs.submit(
            "ingest",
            {
                "document_ids": [document_id],
                "stage": document["stage"],
                "mode": "failed",
            },
            f"失敗したチャンクを再試行：{document['title']}",
        )

    def delete_document(self, document_id: str) -> Dict[str, Any]:
        document = self._document(document_id)
        self._require_idle(document)
        if not document["in_memory"]:
            self.repo.delete_document(document_id)
            self.files.delete(document_id)
            return {"deleted": True, "job": None}
        self.repo.update_document(document_id, status="withdrawing", error=None)
        return {
            "deleted": False,
            "job": self.jobs.submit(
                "withdraw",
                {"document_id": document_id},
                f"資料をメモリから削除：{document['title']}",
            ),
        }

    def replace_document(
        self,
        document_id: str,
        filename: str,
        data: bytes,
        stage: Optional[int] = None,
        time_note: Optional[str] = None,
        chunk_tokens: Optional[int] = None,
    ) -> Dict[str, Any]:
        old = self._document(document_id)
        self._require_idle(old)
        if not old["in_memory"]:
            raise ConflictError("この資料はまだメモリに登録されていません。削除してから再度アップロードしてください。")
        new = self._create_document(
            filename,
            data,
            time_note if time_note is not None else old["time_note"],
            self._chunk_tokens(chunk_tokens or old["chunk_tokens"]),
            family=old,
        )
        self.repo.update_document(old["id"], status="replacing")
        self.repo.update_document(new["id"], status="queued")
        job = self.jobs.submit(
            "replace",
            {"old_id": old["id"], "new_id": new["id"], "stage": stage},
            f"新しいバージョンに差し替え：{old['title']} v{new['version']}",
        )
        return {"document": self.repo.get_document(new["id"]), "job": job}

    # ================================================================== jobs
    def request_encoder_load(self) -> Optional[Dict[str, Any]]:
        if self.encoder.loaded:
            return None
        for job in self.jobs.list(active_only=True):
            if job["kind"] == "load_encoder":
                return job
        return self.jobs.submit(
            "load_encoder",
            {},
            f"意味エンコーダーを読み込み：{self.settings.encoder.name if self.settings.encoder.provider != 'hashing' else 'ハッシュエンコーダー'}",
        )

    def _ensure_encoder(
        self, context: JobContext, encoder: Optional[ManagedEncoder] = None
    ) -> None:
        encoder = encoder or self.encoder
        if not encoder.loaded:
            context.progress(0.01, "意味エンコーダーを読み込んでいます")
            encoder.load()

    def _job_load_encoder(
        self, context: JobContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        context.progress(
            0.05,
            f"エンコーダーを読み込み：{self.encoder.identity().get('model', self.encoder.provider)}",
        )
        info = self.encoder.load()
        if self._reader is None:
            self._open_reader()
        return info

    def _ingest_progress(
        self, context: JobContext, low: float = 0.0, high: float = 1.0
    ) -> Callable[[str, int, int], None]:
        def report(phase: str, done: int, total: int) -> None:
            start, end, label = INGEST_PHASES[phase]
            fraction = start + (end - start) * (done / total if total else 1.0)
            context.progress(
                low + (high - low) * fraction,
                f"{label} {done}/{total}" if total else label,
            )

        return report

    @staticmethod
    def _chunk_records(
        document: Dict[str, Any], rows: List[Dict[str, Any]], stage: int
    ) -> List[Chunk]:
        return [
            Chunk(
                content=row["content"],
                source_id=f"{document['title']} v{document['version']}",
                metadata={
                    "document_id": document["id"],
                    "title": document["title"],
                    "file": document["filename"],
                    "page": row["page"],
                    "char_start": row["char_start"],
                    "char_end": row["char_end"],
                    "chunk_index": row["idx"],
                    "time_note": document["time_note"],
                },
                stage=stage,
            )
            for row in rows
        ]

    def _ingest_documents_into(
        self,
        engram: SparseEngram,
        context: JobContext,
        documents: List[Dict[str, Any]],
        stage: int,
        mode: str,
        low: float = 0.0,
        high: float = 1.0,
    ) -> Tuple[Any, Dict[str, Dict[str, Any]]]:
        chunks: List[Chunk] = []
        plan: Dict[str, Dict[str, Any]] = {}
        for document in documents:
            rows = self.repo.chunks(
                document["id"], status="failed" if mode == "failed" else None
            )
            document_stage = (
                document["stage"] if mode == "failed" and document["stage"] else stage
            )
            plan[document["id"]] = {
                "passages": [row["passage_id"] for row in rows],
                "stage": document_stage,
                "chunks": len(rows),
            }
            chunks.extend(self._chunk_records(document, rows, document_stage))
        if not chunks:
            raise StudioError("登録するチャンクがありません。")
        report = engram.ingest(
            chunks, stage=stage, progress=self._ingest_progress(context, low, high)
        )
        failed = set(report.extraction_failures)
        summary = {
            key: value
            for key, value in report.to_dict().items()
            if key not in ("extraction_failures", "coverage_failures")
        }
        summary["coverage_failures"] = len(report.coverage_failures)
        updates = {}
        for document_id, item in plan.items():
            failed_here = sorted(set(item["passages"]) & failed)
            updates[document_id] = {
                "action": "ingested",
                "stage": item["stage"],
                "passages": item["passages"],
                "failed": failed_here,
                "report": {
                    "batch": summary,
                    "chunks_written": item["chunks"],
                    "chunks_failed": len(failed_here),
                },
            }
        return report, updates

    def _job_ingest(
        self, context: JobContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        documents = [
            self._document(document_id) for document_id in payload["document_ids"]
        ]
        if payload.get("mode", "all") == "all":
            # A retried job must not ingest documents that an earlier attempt already committed.
            for document in documents:
                if document["in_memory"]:
                    self.repo.update_document(
                        document["id"], status=self._stable_status(document)
                    )
            documents = [
                document for document in documents if not document["in_memory"]
            ]
            if not documents:
                return {"skipped": True, "reason": "すべての資料がメモリに登録済みです"}
        ids = [document["id"] for document in documents]
        for document_id in ids:
            self.repo.update_document(document_id, status="ingesting")
        try:
            self._ensure_encoder(context)
            mode = payload.get("mode", "all")

            def operation(engram: SparseEngram):
                stage = (
                    payload.get("stage")
                    or (documents[0]["stage"] if mode == "failed" else None)
                    or engram.fabric.latest_stage + 1
                )
                report, updates = self._ingest_documents_into(
                    engram, context, documents, int(stage), mode
                )
                return report, {"document_updates": updates, "stage": int(stage)}

            with self.llm.track_extraction() as usage:
                report, details = self._write_version(
                    context,
                    f"資料 {len(documents)} 件を登録（ステージ {payload.get('stage') or '自動'}）",
                    operation,
                )
        except BaseException as exc:
            self._restore_documents(
                ids,
                (
                    f"登録が完了しませんでした：{exc}"
                    if not isinstance(exc, KeyboardInterrupt)
                    else "登録が中断されました"
                ),
            )
            raise
        self._apply_document_updates(details["document_updates"])
        return {
            "stage": details["stage"],
            "report": report.to_dict(),
            "usage": usage.summary(),
            "counts": details["counts"],
        }

    def _job_withdraw(
        self, context: JobContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        document = self._document(payload["document_id"])
        passages = {row["passage_id"] for row in self.repo.chunks(document["id"])}

        def operation(engram: SparseEngram):
            context.progress(0.2, "共有チャンクを確認しています")
            shared = self.repo.passages_referenced_elsewhere(
                passages, exclude_document_ids=[document["id"]]
            )
            targets = sorted(passages - shared)
            context.progress(0.5, f"{len(targets)} 件のチャンクをメモリから削除しています")
            outcome = (
                engram.withdraw(targets)
                if targets
                else {
                    "withdrawn_passages": 0,
                    "removed_engrams": 0,
                    "retained_engrams": 0,
                }
            )
            outcome["shared_passages_kept"] = len(shared & passages)
            return outcome, {
                "document_updates": {document["id"]: {"action": "deleted"}}
            }

        try:
            outcome, details = self._write_version(
                context, f"資料をメモリから削除：{document['title']}", operation
            )
        except BaseException as exc:
            self._restore_documents([document["id"]], f"メモリからの削除が完了しませんでした：{exc}")
            raise
        self._apply_document_updates(details["document_updates"])
        return {**outcome, "counts": details["counts"]}

    def _job_replace(
        self, context: JobContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        old, new = self._document(payload["old_id"]), self._document(payload["new_id"])
        self.repo.update_document(new["id"], status="ingesting")
        try:
            self._ensure_encoder(context)

            def operation(engram: SparseEngram):
                stage = int(payload.get("stage") or engram.fabric.latest_stage + 1)
                report, updates = self._ingest_documents_into(
                    engram, context, [new], stage, "all", 0.0, 0.85
                )
                old_passages = {
                    row["passage_id"] for row in self.repo.chunks(old["id"])
                }
                kept = self.repo.passages_referenced_elsewhere(
                    old_passages,
                    exclude_document_ids=[old["id"]],
                    extra_document_ids=[new["id"]],
                )
                context.progress(0.9, "旧バージョンにしかないチャンクをメモリから削除しています")
                withdrawn = (
                    engram.withdraw(sorted(old_passages - kept))
                    if old_passages - kept
                    else {"withdrawn_passages": 0, "removed_engrams": 0}
                )
                updates[old["id"]] = {"action": "superseded"}
                return {
                    "report": report.to_dict(),
                    "withdrawn": withdrawn,
                    "reused_passages": len(old_passages & kept),
                }, {"document_updates": updates, "stage": stage}

            with self.llm.track_extraction() as usage:
                outcome, details = self._write_version(
                    context, f"資料を差し替え：{old['title']} → v{new['version']}", operation
                )
        except BaseException as exc:
            self._restore_documents([old["id"]], f"差し替えが完了しませんでした：{exc}")
            self.repo.update_document(
                new["id"], status="parsed", error=f"差し替えが完了しませんでした：{exc}"
            )
            raise
        self._apply_document_updates(details["document_updates"])
        return {**outcome, "usage": usage.summary(), "counts": details["counts"]}

    def rebuild_index(self, address: Dict[str, Any]) -> Dict[str, Any]:
        try:
            updated = self.settings.with_section("address", address)
        except (TypeError, ValueError) as exc:
            raise StudioError(str(exc)) from exc
        self.engram_config(updated)
        return self.jobs.submit(
            "rebuild_index", {"address": asdict(updated.address)}, "疎アドレスインデックスを再構築"
        )

    def _job_rebuild_index(
        self, context: JobContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        updated = self.settings.with_section("address", payload["address"])
        new_config = self.engram_config(updated)

        def operation(engram: SparseEngram):
            context.progress(0.3, "新しい設定ですべての記憶痕跡のアドレスを再登録しています")
            outcome = engram.rebuild_address_index(**payload["address"])
            outcome.pop("memory", None)
            return outcome, {}

        outcome, details = self._write_version(
            context, "疎アドレスインデックスを再構築", operation, reader_config=new_config
        )
        self._save_settings(replace(self.settings, address=updated.address))
        return {
            **outcome,
            "counts": details["counts"],
            "radius": self._reader_or_raise().radius,
        }

    def reencode_memory(self, encoder_values: Dict[str, Any]) -> Dict[str, Any]:
        try:
            updated = self.settings.with_section("encoder", encoder_values)
        except (TypeError, ValueError) as exc:
            raise StudioError(str(exc)) from exc
        self.engram_config(updated)
        return self.jobs.submit(
            "reencode",
            {"encoder": asdict(updated.encoder)},
            f"新しいエンコーダーでメモリを再構築：{updated.encoder.name}",
        )

    def _job_reencode(
        self, context: JobContext, payload: Dict[str, Any]
    ) -> Dict[str, Any]:
        updated = self.settings.with_section("encoder", payload["encoder"])
        config = self.engram_config(updated)
        new_encoder = ManagedEncoder(config, factory=self._encoder_factory)
        context.progress(0.02, "新しいエンコーダーを読み込んでいます")
        new_encoder.load()
        current = self.store.current()
        documents = self.repo.in_memory_documents()
        stages = sorted({document["stage"] or 1 for document in documents})

        def prepare(path: str) -> None:
            source = os.path.join(
                current.path, "fabric", DualLayerMemoryFabric.EXTRACTIONS_FILE
            )
            if os.path.exists(source):
                os.makedirs(os.path.join(path, "fabric"), exist_ok=True)
                shutil.copy2(
                    source,
                    os.path.join(
                        path, "fabric", DualLayerMemoryFabric.EXTRACTIONS_FILE
                    ),
                )

        def operation(engram: SparseEngram):
            updates: Dict[str, Dict[str, Any]] = {}
            for position, stage in enumerate(stages):
                group = [
                    document
                    for document in documents
                    if (document["stage"] or 1) == stage
                ]
                low, high = 0.05 + 0.9 * position / len(stages), 0.05 + 0.9 * (
                    position + 1
                ) / len(stages)
                _, group_updates = self._ingest_documents_into(
                    engram, context, group, stage, "all", low, high
                )
                updates.update(group_updates)
            return {"documents": len(documents), "stages": stages}, {
                "document_updates": updates
            }

        try:
            with self.llm.track_extraction() as usage:
                outcome, details = self._write_version(
                    context,
                    f"新しいエンコーダーでメモリを再構築：{updated.encoder.name}",
                    operation,
                    writer_config=config,
                    encoder=new_encoder,
                    from_current=False,
                    prepare=prepare,
                )
        except BaseException:
            new_encoder.close()
            raise
        previous, self.encoder = self.encoder, new_encoder
        self._save_settings(replace(self.settings, encoder=updated.encoder))
        self._apply_document_updates(details["document_updates"])
        previous.close()
        return {**outcome, "usage": usage.summary(), "counts": details["counts"]}

    # ================================================================== questions
    def _require_encoder_ready(self) -> None:
        if not self.encoder.loaded:
            state = self.encoder.status()
            if state["state"] == "error":
                raise UnavailableError(f"意味エンコーダーを読み込めませんでした：{state['error']}")
            raise UnavailableError("意味エンコーダーを読み込んでいます。しばらくお待ちください。")

    def _engram_labels(
        self, reader: SparseEngram, engram_ids: Iterable[str]
    ) -> Dict[str, Dict[str, Any]]:
        labels = {}
        for engram_id in set(engram_ids):
            if reader.fabric.has_engram(engram_id):
                engram = reader.fabric.engram(engram_id)
                labels[engram_id] = {
                    "subject": engram.subject,
                    "relation": engram.relation,
                    "target": engram.target,
                    "scene": engram.scene.specified(),
                    "coverage_failure": engram_id in reader.sdm.coverage_failures,
                }
        return labels

    @staticmethod
    def _trace_engram_ids(trace: Dict[str, Any]) -> List[str]:
        ids = []
        for round_trace in trace.get("rounds", []):
            for key in (
                "semantic_rank",
                "primed_rank",
                "candidate_pool",
                "recognized",
                "conflicts",
            ):
                ids.extend(round_trace.get(key) or [])
            ids.extend((round_trace.get("support_scores") or {}).keys())
        return ids

    def _sources(
        self, reader: SparseEngram, result: RecallResult
    ) -> List[Dict[str, Any]]:
        documents = self.repo.sources_for_passages(result.passage_ids)
        sources = []
        for rank, (passage_id, content, score, origin) in enumerate(
            zip(result.passage_ids, result.passages, result.scores, result.origins),
            start=1,
        ):
            engrams = [
                engram_id
                for engram_id in reader.fabric.engrams_of(passage_id)
                if reader.fabric.has_engram(engram_id)
            ]
            sources.append(
                {
                    "rank": rank,
                    "passage_id": passage_id,
                    "score": round(float(score), 6),
                    "origin": origin,
                    "content": content,
                    "stage": reader.fabric.passage(passage_id).get("stage"),
                    "scene_label": result.trace.selected_scene_labels.get(passage_id),
                    "documents": documents.get(passage_id, []),
                    "engram_ids": engrams[:12],
                }
            )
        return sources

    def _run_question(
        self, question: str, mode: str, variant: Optional[str]
    ) -> Dict[str, Any]:
        reader = self._reader_or_raise()
        self._require_encoder_ready()
        if variant not in (None, "", "full") and variant not in RETRIEVAL_VARIANTS:
            raise StudioError(f"不明な検索方式です：{variant}")
        variant = None if variant in (None, "", "full") else variant
        error = None
        started = time.perf_counter()
        with self._query_lock, self.llm.track() as usage:
            try:
                run = reader.recall([question], variant=variant)
                if mode == "answer":
                    try:
                        run = reader.answer(run, variant=variant)
                    except Exception as exc:
                        error = f"回答を生成できませんでした：{type(exc).__name__}: {exc}"
            except Exception as exc:
                raise StudioError(f"検索に失敗しました：{type(exc).__name__}: {exc}") from exc
        result = run[0]
        trace = result.trace.to_dict()
        current = self.store.current()
        return {
            "question": question,
            "mode": mode,
            "variant": variant or "full",
            "answer": result.answer,
            "response": result.response,
            "error": error,
            "sources": self._sources(reader, result),
            "trace": trace,
            "engram_labels": self._engram_labels(
                reader,
                self._trace_engram_ids(trace)
                + [
                    eid
                    for s in result.passage_ids
                    for eid in reader.fabric.engrams_of(s)
                ],
            ),
            "usage": usage.summary(),
            "latency_seconds": round(time.perf_counter() - started, 3),
            "memory_version": current.name if current else None,
            "retrieval_settings": asdict(self.settings.retrieval),
            "llm_model": self.settings.llm.name,
        }

    def ask(
        self,
        question: str,
        conversation_id: Optional[str] = None,
        mode: str = "answer",
        variant: Optional[str] = None,
    ) -> Dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise StudioError("質問を入力してください。")
        if mode not in ("answer", "recall"):
            raise StudioError("mode は answer または recall を指定してください。")
        payload = self._run_question(question, mode, variant)
        if conversation_id:
            if self.repo.get_conversation(conversation_id) is None:
                raise NotFoundError("チャットが見つかりません。")
        else:
            conversation_id = self.repo.create_conversation(question[:40])["id"]
        self.repo.add_message(
            conversation_id,
            "user",
            question,
            {"mode": mode, "variant": payload["variant"]},
        )
        content = (
            payload["answer"]
            if mode == "answer" and payload["answer"] is not None
            else ""
        )
        message = self.repo.add_message(conversation_id, "assistant", content, payload)
        return {"conversation_id": conversation_id, "message": message}

    def compare_variants(
        self, question: str, variants: Sequence[str]
    ) -> Dict[str, Any]:
        question = (question or "").strip()
        if not question:
            raise StudioError("質問を入力してください。")
        variants = list(
            dict.fromkeys(variants or ["full", "no_priming", "no_sdm", "neither"])
        )
        if len(variants) > len(RETRIEVAL_VARIANTS):
            raise StudioError("選択した検索方式が多すぎます。")
        results = []
        for variant in variants:
            payload = self._run_question(question, "recall", variant)
            results.append(
                {
                    key: payload[key]
                    for key in (
                        "variant",
                        "sources",
                        "trace",
                        "engram_labels",
                        "usage",
                        "latency_seconds",
                    )
                }
            )
        return {"question": question, "results": results}

    def message(self, message_id: str) -> Dict[str, Any]:
        message = self.repo.get_message(message_id)
        if message is None:
            raise NotFoundError("記録が見つかりません。")
        return message

    # ================================================================== memory exploration
    def memory_report(self) -> Dict[str, Any]:
        reader = self._reader_or_raise()
        report = reader.memory_report()
        current = self.store.current()
        report["version"] = (
            {
                "name": current.name,
                **{
                    key: current.commit.get(key)
                    for key in ("label", "committed_at", "parent")
                },
            }
            if current
            else None
        )
        report["documents"] = dict(
            Counter(document["status"] for document in self.repo.list_documents())
        )
        report["settings"] = {"radius": reader.radius, **asdict(self.settings.address)}
        return report

    def list_engrams(
        self,
        query: str = "",
        scene: str = "any",
        flag: str = "all",
        offset: int = 0,
        limit: int = 50,
    ) -> Dict[str, Any]:
        reader = self._reader_or_raise()
        fabric = reader.fabric
        needle = normalize_text(query)
        conflict_ids = set()
        if flag == "conflict":
            for group in fabric.conflict_groups():
                conflict_ids.update(group["affirmed"] + group["negated"])
        items = []
        for engram_id in reversed(fabric.engram_ids()):
            payload = fabric.engram_payload(engram_id)
            scene_values = {
                key: value
                for key, value in (payload.get("scene") or {}).items()
                if value
            }
            if (
                scene == "with"
                and not scene_values
                or scene == "without"
                and scene_values
            ):
                continue
            if flag == "uncovered" and engram_id not in reader.sdm.coverage_failures:
                continue
            if flag == "conflict" and engram_id not in conflict_ids:
                continue
            if needle and needle not in normalize_text(
                " ".join(
                    [
                        payload["subject"],
                        payload["relation"],
                        payload["target"],
                        *scene_values.values(),
                    ]
                )
            ):
                continue
            items.append((engram_id, payload, scene_values))
        page = items[offset : offset + limit]
        return {
            "total": len(items),
            "offset": offset,
            "items": [
                {
                    "id": engram_id,
                    "subject": payload["subject"],
                    "relation": payload["relation"],
                    "target": payload["target"],
                    "scene": scene_values,
                    "first_stage": payload.get("first_stage"),
                    "sources": len(fabric.passages_of(engram_id)),
                    "activated": int(reader.sdm.locations_of(engram_id).size),
                    "coverage_failure": engram_id in reader.sdm.coverage_failures,
                }
                for engram_id, payload, scene_values in page
            ],
        }

    def engram_detail(self, engram_id: str) -> Dict[str, Any]:
        reader = self._reader_or_raise()
        if not reader.fabric.has_engram(engram_id):
            raise NotFoundError("記憶痕跡が見つかりません。資料とともにメモリから削除された可能性があります。")
        detail = reader.describe_engram(engram_id)
        documents = self.repo.sources_for_passages(
            link["passage_id"] for link in detail["evidence"]
        )
        for link in detail["evidence"]:
            link["content"] = reader.fabric.passage_text(link["passage_id"])
            link["documents"] = documents.get(link["passage_id"], [])
        neighbours = []
        locations = reader.sdm.locations_of(engram_id)
        if locations.size:
            support = reader.sdm.support_scores(locations.tolist())
            ranked = sorted(
                (
                    (other, score)
                    for other, score in support.items()
                    if other != engram_id
                ),
                key=lambda item: (-item[1], item[0]),
            )[:10]
            labels = self._engram_labels(reader, [other for other, _ in ranked])
            neighbours = [
                {"id": other, "support": round(score, 6), **labels.get(other, {})}
                for other, score in ranked
            ]
        detail["neighbours"] = neighbours
        detail["activated_count"] = len(detail["activated_locations"])
        detail["activated_locations"] = detail["activated_locations"][:200]
        return detail

    def conflicts(self) -> List[Dict[str, Any]]:
        reader = self._reader_or_raise()
        groups = reader.find_conflicts()
        for group in groups:
            group["labels"] = self._engram_labels(
                reader, group["affirmed"] + group["negated"]
            )
        return groups

    def address_diagnostic(self, max_pairs: int = 1000) -> Dict[str, Any]:
        reader = self._reader_or_raise()
        return reader.address_diagnostic(max_pairs=max(10, min(int(max_pairs), 5000)))

    def versions(self) -> List[Dict[str, Any]]:
        versions = self.store.list_versions()
        for version in versions:
            version.pop("files", None)
        return versions

    # ================================================================== models and status
    def test_llm(
        self, values: Optional[Dict[str, Any]] = None, api_key: Optional[str] = None
    ) -> Dict[str, Any]:
        settings = (
            self.settings.with_section("llm", values) if values else self.settings
        )
        config = self.engram_config(settings)
        key = api_key or self._api_key(settings)[0]
        try:
            client = self._llm_factory(config, key)
        except Exception as exc:
            return {
                "ok": False,
                "stage": "client",
                "error": f"{type(exc).__name__}: {exc}",
            }
        nonce = uuid.uuid4().hex[:8]
        result: Dict[str, Any] = {
            "ok": False,
            "model": settings.llm.name,
            "endpoint": settings.llm.base_url or "https://api.openai.com/v1",
        }
        try:
            messages = [
                {
                    "role": "system",
                    "content": "You are a connection test. Reply with one JSON object only.",
                },
                {
                    "role": "user",
                    "content": f'Return exactly {{"ok": true, "nonce": "{nonce}"}}',
                },
            ]
            started = time.perf_counter()
            try:
                response = client.generate(
                    messages,
                    purpose="connection_test",
                    max_tokens=200,
                    json_mode=settings.llm.json_mode,
                )
            except Exception as exc:
                result.update(stage="request", error=f"{type(exc).__name__}: {exc}")
                return result
            result["latency_ms"] = round((time.perf_counter() - started) * 1000)
            result["reply"] = response.text[:300]
            try:
                result["json_ok"] = (
                    extract_json_object(response.text).get("nonce") == nonce
                )
            except ValueError:
                result["json_ok"] = False
            extractor = SceneEngramExtractor(
                client,
                self.prompts,
                max_workers=1,
                max_tokens=1024,
                json_mode=settings.llm.json_mode,
            )
            started = time.perf_counter()
            output = extractor.extract(
                f"connection-test-{nonce}",
                SAMPLE_PASSAGE,
                source_id=f"connection-test-{nonce}",
            )
            result["extraction"] = {
                "ok": output.error is None and bool(output.engrams),
                "latency_ms": round((time.perf_counter() - started) * 1000),
                "engrams": [engram.to_dict() for engram in output.engrams],
                "dropped_conditions": output.dropped_conditions,
                "error": output.error,
            }
            result["ok"] = result["json_ok"] and result["extraction"]["ok"]
            return result
        finally:
            client.close()

    def test_encoder(self) -> Dict[str, Any]:
        self._require_encoder_ready()
        question = "Who was responsible for Project Atlas in 2024?"
        documents = [
            "Zhang San was responsible for Project Atlas in 2024.",
            "The museum exhibits historical maps.",
        ]
        started = time.perf_counter()
        query = self.encoder.encode([question], purpose="query")
        passages = self.encoder.encode(documents, purpose="document")
        elapsed = time.perf_counter() - started
        scores = (passages @ query[0]).tolist()
        return {
            "ok": scores[0] > scores[1],
            "dim": int(query.shape[1]),
            "latency_ms": round(elapsed * 1000),
            "relevant_score": round(scores[0], 4),
            "unrelated_score": round(scores[1], 4),
            "info": self.encoder.info,
        }

    def system_info(self) -> Dict[str, Any]:
        return {"gpu": gpu_info(), "data_dir": self.data_dir}

    def status(self) -> Dict[str, Any]:
        with self._reader_lock:
            reader = self._reader
        current = self.store.current()
        _, key_source = self._api_key()
        memory = {
            "version": current.name if current else None,
            "committed_at": current.commit.get("committed_at") if current else None,
            "error": self.memory_error,
        }
        if reader is not None:
            memory.update(self._counts(reader))
        return {
            "app_version": __version__,
            "data_dir": self.data_dir,
            "started_at": self.started_at,
            "llm": {
                "available": self.llm.available,
                "model": self.settings.llm.name,
                "endpoint": self.settings.llm.base_url or "https://api.openai.com/v1",
                "reason": self.llm.reason,
                "api_key_source": key_source,
                "usage_since_start": self.llm.usage_summary().get("total"),
            },
            "encoder": self.encoder.status(),
            "memory": memory,
            "jobs": {"active": len(self.repo.list_jobs(active_only=True))},
            "notices": self.notices,
        }
