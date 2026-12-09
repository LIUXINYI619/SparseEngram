"""Serial background jobs with progress, cancellation and restart recovery.

Every operation that changes memory (ingestion, withdrawal, replacement,
rebuilds) and model loading runs here, one job at a time, so two operations
never modify memory concurrently. Questions are answered outside the queue
from the last committed memory version.

On start-up, jobs that were running when the program stopped are marked
``interrupted`` (their unfinished memory version was discarded and can be
retried), and jobs that were still queued are resumed.
"""

import queue
import threading
import time
import traceback
from collections import deque
from typing import Any, Callable, Dict, List, Optional

from ..utils.logging_utils import get_logger
from .repository import Repository

logger = get_logger(__name__)

TERMINAL_STATES = ("succeeded", "failed", "cancelled", "interrupted")
PERSIST_INTERVAL = 1.0
EVENT_LIMIT = 60


class JobCancelled(Exception):
    """Raised inside a job when the user cancelled it."""


class JobContext:
    def __init__(self, manager: "JobManager", job_id: str) -> None:
        self.manager = manager
        self.job_id = job_id

    def check(self) -> None:
        if self.job_id in self.manager._cancel_requests:
            raise JobCancelled("タスクはキャンセルされました")

    def progress(self, fraction: float, message: Optional[str] = None) -> None:
        """Report progress in [0, 1]; also the point where cancellation takes effect."""
        self.manager._update_live(
            self.job_id, max(0.0, min(1.0, float(fraction))), message
        )
        self.check()

    def log(self, message: str) -> None:
        self.manager._event(self.job_id, message)


Handler = Callable[[JobContext, Dict[str, Any]], Any]


class JobManager:
    def __init__(self, repository: Repository, handlers: Dict[str, Handler]) -> None:
        self.repository = repository
        self.handlers = handlers
        self._queue: "queue.Queue[Optional[str]]" = queue.Queue()
        self._cancel_requests: set = set()
        self._live: Dict[str, Dict[str, Any]] = {}
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stopping = False
        self._idle = threading.Event()
        self._idle.set()
        self.recovered: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        if self._thread is not None:
            return
        self.recovered = self.repository.interrupt_running_jobs()
        for job in self.repository.queued_jobs():
            self._queue.put(job["id"])
            self._idle.clear()
        self._thread = threading.Thread(
            target=self._worker, name="sparseengram-jobs", daemon=True
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        self._stopping = True
        self._queue.put(None)
        if self._thread is not None:
            self._thread.join(timeout)

    # ------------------------------------------------------------------ public API
    def submit(
        self,
        kind: str,
        payload: Dict[str, Any],
        title: str,
        retry_of: Optional[str] = None,
    ) -> Dict[str, Any]:
        if kind not in self.handlers:
            raise ValueError(f"不明なタスクの種類です：{kind!r}")
        job = self.repository.create_job(kind, title, payload, retry_of=retry_of)
        self._event(job["id"], "実行待ちのキューに追加しました")
        self._idle.clear()
        self._queue.put(job["id"])
        return self.get(job["id"])

    def cancel(self, job_id: str) -> Dict[str, Any]:
        job = self.repository.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] == "queued":
            self.repository.update_job(
                job_id, status="cancelled", message="キャンセル済み", finished_at=time.time()
            )
            self._event(job_id, "開始前にキャンセルしました")
        elif job["status"] == "running":
            self._cancel_requests.add(job_id)
            self._event(job_id, "キャンセルを受け付けました。現在の処理が終わり次第停止します")
        return self.get(job_id)

    def retry(self, job_id: str) -> Dict[str, Any]:
        job = self.repository.get_job(job_id)
        if job is None:
            raise KeyError(job_id)
        if job["status"] not in ("failed", "cancelled", "interrupted"):
            raise ValueError("再試行できるのは、失敗・キャンセル・中断したタスクのみです。")
        return self.submit(job["kind"], job["payload"], job["title"], retry_of=job_id)

    def get(self, job_id: str) -> Optional[Dict[str, Any]]:
        job = self.repository.get_job(job_id)
        if job is None:
            return None
        live = self._live.get(job_id)
        if live:
            if job["status"] == "running":
                job["progress"], job["message"] = live["progress"], live["message"]
            job["events"] = list(live["events"])
        else:
            job["events"] = []
        return job

    def list(self, active_only: bool = False, limit: int = 50) -> List[Dict[str, Any]]:
        return [
            self.get(job["id"])
            for job in self.repository.list_jobs(active_only=active_only, limit=limit)
        ]

    def wait(self, job_id: str, timeout: float = 30.0) -> Dict[str, Any]:
        deadline = time.time() + timeout
        while time.time() < deadline:
            job = self.get(job_id)
            if job and job["status"] in TERMINAL_STATES:
                return job
            time.sleep(0.02)
        raise TimeoutError(f"タスク {job_id} が {timeout} 秒以内に完了しませんでした。")

    def wait_idle(self, timeout: float = 30.0) -> bool:
        return self._idle.wait(timeout)

    # ------------------------------------------------------------------ worker
    def _live_entry(self, job_id: str) -> Dict[str, Any]:
        with self._lock:
            return self._live.setdefault(
                job_id,
                {
                    "progress": 0.0,
                    "message": "",
                    "events": deque(maxlen=EVENT_LIMIT),
                    "persisted_at": 0.0,
                },
            )

    def _event(self, job_id: str, message: str) -> None:
        self._live_entry(job_id)["events"].append(
            {"time": time.time(), "message": message}
        )

    def _update_live(
        self, job_id: str, fraction: float, message: Optional[str]
    ) -> None:
        entry = self._live_entry(job_id)
        entry["progress"] = fraction
        if message and message != entry["message"]:
            entry["message"] = message
            self._event(job_id, message)
        now = time.time()
        if now - entry["persisted_at"] >= PERSIST_INTERVAL:
            entry["persisted_at"] = now
            self.repository.update_job(
                job_id, progress=fraction, message=entry["message"]
            )

    def _worker(self) -> None:
        while True:
            if self._queue.empty():
                self._idle.set()
            job_id = self._queue.get()
            if job_id is None or self._stopping:
                return
            job = self.repository.get_job(job_id)
            if job is None or job["status"] != "queued":
                continue
            self._run(job)

    def _run(self, job: Dict[str, Any]) -> None:
        job_id = job["id"]
        self.repository.update_job(
            job_id,
            status="running",
            started_at=time.time(),
            message="実行を開始しました",
            progress=0.0,
        )
        self._event(job_id, "実行を開始しました")
        context = JobContext(self, job_id)
        try:
            result = self.handlers[job["kind"]](context, job["payload"])
        except JobCancelled:
            self.repository.update_job(
                job_id,
                status="cancelled",
                message="キャンセルしました。メモリは前のバージョンを維持しています",
                finished_at=time.time(),
            )
            self._event(job_id, "キャンセルしました。メモリは前のバージョンを維持しています")
        except Exception as exc:
            logger.exception("Job %s failed", job_id)
            detail = f"{type(exc).__name__}: {exc}"
            self.repository.update_job(
                job_id,
                status="failed",
                error=detail,
                message="タスクに失敗しました",
                finished_at=time.time(),
            )
            self._event(job_id, f"失敗：{detail}")
            self._event(job_id, traceback.format_exc(limit=3).strip().splitlines()[-1])
        else:
            self.repository.update_job(
                job_id,
                status="succeeded",
                progress=1.0,
                message="完了しました",
                result=result,
                finished_at=time.time(),
            )
            self._event(job_id, "完了しました")
        finally:
            self._cancel_requests.discard(job_id)
