"""HTTP interface and web entry point of SparseEngram Studio.

Run ``sparseengram-studio`` (or ``python -m sparseengram.web``) and open
http://127.0.0.1:8765. The server listens on the loopback interface only,
rejects requests whose Host header is not local (DNS-rebinding protection)
and requires a custom header on every state-changing request, which browsers
cannot attach to cross-site form posts.
"""

import argparse
import logging
import os
import threading
import webbrowser
from typing import Any, Dict, List, Optional

from .service import StudioError, StudioService

STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")
CLIENT_HEADER = "x-sparseengram-client"
MAX_UPLOAD_BYTES = 200 * 1024 * 1024
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1", "[::1]"}


def create_app(service: StudioService, allowed_hosts: Optional[set] = None):
    try:
        from fastapi import Body, FastAPI, File, Form, Request, UploadFile
        from fastapi.responses import FileResponse, JSONResponse
        from fastapi.staticfiles import StaticFiles
    except ImportError as exc:
        raise ImportError(
            'SparseEngram Studio requires: pip install -e ".[web]"'
        ) from exc

    allowed_hosts = {host.lower() for host in (allowed_hosts or LOCAL_HOSTS)}
    app = FastAPI(
        title="SparseEngram Studio",
        docs_url="/api/docs",
        redoc_url=None,
        openapi_url="/api/openapi.json",
    )
    app.state.service = service

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        host = (request.headers.get("host") or "").lower()
        hostname = (
            host.rsplit(":", 1)[0]
            if not host.startswith("[")
            else host.split("]")[0] + "]"
        )
        if hostname not in allowed_hosts:
            return JSONResponse({"detail": "このホストからのアクセスは許可されていません。"}, status_code=403)
        if request.url.path.startswith("/api/") and request.method not in (
            "GET",
            "HEAD",
            "OPTIONS",
        ):
            if request.headers.get(CLIENT_HEADER) != "studio":
                return JSONResponse(
                    {"detail": "クライアントヘッダーがありません。"}, status_code=403
                )
        return await call_next(request)

    @app.exception_handler(StudioError)
    async def studio_error(request: Request, exc: StudioError):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.exception_handler(KeyError)
    async def missing(request: Request, exc: KeyError):
        return JSONResponse({"detail": f"見つかりません：{exc}"}, status_code=404)

    async def read_upload(upload: UploadFile) -> bytes:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise StudioError(
                f"ファイル {upload.filename} は上限の {MAX_UPLOAD_BYTES // 1024 // 1024} MB を超えています。"
            )
        return data

    def optional_int(value: Optional[str]) -> Optional[int]:
        if value in (None, "", "auto"):
            return None
        try:
            return int(value)
        except ValueError as exc:
            raise StudioError(f"有効な整数ではありません：{value}") from exc

    # ------------------------------------------------------------------ pages
    @app.get("/", include_in_schema=False)
    def index():
        return FileResponse(
            os.path.join(STATIC_DIR, "index.html"),
            headers={"Cache-Control": "no-store"},
        )

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    # ------------------------------------------------------------------ status and settings
    @app.get("/api/status")
    def status():
        return service.status()

    @app.get("/api/system")
    def system():
        return service.system_info()

    @app.get("/api/settings")
    def get_settings():
        return service.public_settings()

    @app.put("/api/settings/{section}")
    def put_settings(section: str, body: Dict[str, Any] = Body(...)):
        values = {
            key: value
            for key, value in (body.get("values") or {}).items()
            if key not in ("api_key_set", "api_key_source")
        }
        return service.update_settings(
            section,
            values,
            api_key=body.get("api_key"),
            clear_api_key=bool(body.get("clear_api_key")),
        )

    @app.post("/api/settings/test-llm")
    def test_llm(body: Dict[str, Any] = Body(default={})):
        values = {
            key: value
            for key, value in (body.get("values") or {}).items()
            if key not in ("api_key_set", "api_key_source")
        }
        return service.test_llm(values or None, api_key=body.get("api_key") or None)

    @app.post("/api/settings/test-encoder")
    def test_encoder():
        return service.test_encoder()

    @app.post("/api/settings/load-encoder")
    def load_encoder():
        return {"job": service.request_encoder_load()}

    # ------------------------------------------------------------------ documents
    @app.get("/api/documents")
    def documents(include_superseded: bool = False):
        return service.list_documents(include_superseded)

    @app.post("/api/documents")
    async def upload(
        files: List[UploadFile] = File(...),
        stage: Optional[str] = Form(None),
        time_note: Optional[str] = Form(None),
        chunk_tokens: Optional[str] = Form(None),
        auto_ingest: bool = Form(False),
    ):
        payload = [
            (upload.filename or "document.txt", await read_upload(upload))
            for upload in files
        ]
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(
            service.upload_documents,
            payload,
            optional_int(stage),
            time_note,
            optional_int(chunk_tokens),
            auto_ingest,
        )

    @app.post("/api/documents/ingest")
    def ingest(body: Dict[str, Any] = Body(...)):
        return {
            "job": service.ingest_documents(
                body.get("document_ids") or [], optional_int(body.get("stage"))
            )
        }

    @app.get("/api/documents/{document_id}")
    def document(document_id: str):
        return service.document_detail(document_id)

    @app.get("/api/documents/{document_id}/preview")
    def document_preview(document_id: str):
        return service.document_preview(document_id)

    @app.get("/api/documents/{document_id}/file")
    def document_file(document_id: str):
        record = service.document_detail(document_id)
        return FileResponse(
            service.files.path(document_id, record["filename"]),
            filename=record["filename"],
        )

    @app.patch("/api/documents/{document_id}")
    def patch_document(document_id: str, body: Dict[str, Any] = Body(...)):
        return service.update_document_note(document_id, body.get("time_note"))

    @app.post("/api/documents/{document_id}/rechunk")
    def rechunk(document_id: str, body: Dict[str, Any] = Body(...)):
        return service.rechunk_document(
            document_id,
            int(body.get("chunk_tokens") or service.settings.ingestion.chunk_tokens),
        )

    @app.post("/api/documents/{document_id}/retry")
    def retry_document(document_id: str):
        return {"job": service.retry_document(document_id)}

    @app.post("/api/documents/{document_id}/replace")
    async def replace_document(
        document_id: str,
        file: UploadFile = File(...),
        stage: Optional[str] = Form(None),
        time_note: Optional[str] = Form(None),
        chunk_tokens: Optional[str] = Form(None),
    ):
        data = await read_upload(file)
        from starlette.concurrency import run_in_threadpool

        return await run_in_threadpool(
            service.replace_document,
            document_id,
            file.filename or "document.txt",
            data,
            optional_int(stage),
            time_note,
            optional_int(chunk_tokens),
        )

    @app.delete("/api/documents/{document_id}")
    def delete_document(document_id: str):
        return service.delete_document(document_id)

    # ------------------------------------------------------------------ jobs
    @app.get("/api/jobs")
    def jobs(active: bool = False, limit: int = 30):
        return service.jobs.list(active_only=active, limit=min(limit, 200))

    @app.get("/api/jobs/{job_id}")
    def job(job_id: str):
        record = service.jobs.get(job_id)
        if record is None:
            raise KeyError(job_id)
        return record

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        return service.jobs.cancel(job_id)

    @app.post("/api/jobs/{job_id}/retry")
    def retry_job(job_id: str):
        try:
            return service.jobs.retry(job_id)
        except ValueError as exc:
            raise StudioError(str(exc)) from exc

    # ------------------------------------------------------------------ conversations and questions
    @app.get("/api/conversations")
    def conversations():
        return service.repo.list_conversations()

    @app.post("/api/conversations")
    def create_conversation(body: Dict[str, Any] = Body(default={})):
        return service.repo.create_conversation((body.get("title") or "新しいチャット")[:80])

    @app.patch("/api/conversations/{conversation_id}")
    def rename_conversation(conversation_id: str, body: Dict[str, Any] = Body(...)):
        service.repo.rename_conversation(
            conversation_id, (body.get("title") or "名前のないチャット")[:80]
        )
        return service.repo.get_conversation(conversation_id)

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str):
        service.repo.delete_conversation(conversation_id)
        return {"deleted": True}

    @app.get("/api/conversations/{conversation_id}/messages")
    def messages(conversation_id: str):
        return service.repo.messages(conversation_id)

    @app.post("/api/chat")
    def chat(body: Dict[str, Any] = Body(...)):
        return service.ask(
            body.get("question", ""),
            body.get("conversation_id"),
            body.get("mode", "answer"),
            body.get("variant"),
        )

    @app.get("/api/messages/{message_id}")
    def message(message_id: str):
        return service.message(message_id)

    @app.get("/api/diagnostics/recent")
    def recent(limit: int = 30):
        return service.repo.recent_questions(min(limit, 200))

    @app.post("/api/diagnostics/compare")
    def compare(body: Dict[str, Any] = Body(...)):
        return service.compare_variants(
            body.get("question", ""), body.get("variants") or []
        )

    # ------------------------------------------------------------------ memory
    @app.get("/api/memory/report")
    def memory_report():
        return service.memory_report()

    @app.get("/api/memory/engrams")
    def engrams(
        q: str = "",
        scene: str = "any",
        flag: str = "all",
        offset: int = 0,
        limit: int = 50,
    ):
        return service.list_engrams(
            q, scene, flag, max(0, offset), max(1, min(limit, 200))
        )

    @app.get("/api/memory/engrams/{engram_id}")
    def engram(engram_id: str):
        return service.engram_detail(engram_id)

    @app.get("/api/memory/conflicts")
    def conflicts():
        return service.conflicts()

    @app.post("/api/memory/diagnostic")
    def diagnostic(body: Dict[str, Any] = Body(default={})):
        return service.address_diagnostic(int(body.get("max_pairs") or 1000))

    @app.get("/api/memory/versions")
    def versions():
        return service.versions()

    @app.post("/api/memory/rebuild-index")
    def rebuild_index(body: Dict[str, Any] = Body(...)):
        return {"job": service.rebuild_index(body.get("address") or {})}

    @app.post("/api/memory/reencode")
    def reencode(body: Dict[str, Any] = Body(...)):
        return {"job": service.reencode_memory(body.get("encoder") or {})}

    return app


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SparseEngram Studio: local web workbench"
    )
    parser.add_argument(
        "--data-dir",
        default=os.environ.get(
            "SPARSEENGRAM_HOME", os.path.join(os.getcwd(), "studio_data")
        ),
        help="Where memory, documents, chats and settings are stored",
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--allow-remote",
        action="store_true",
        help="Allow binding to a non-loopback address (exposes your memory on the network)",
    )
    parser.add_argument(
        "--open", action="store_true", help="Open the browser after start-up"
    )
    parser.add_argument("--log-level", default="info")
    return parser.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    if args.host not in LOCAL_HOSTS and not args.allow_remote:
        raise SystemExit(
            "Refusing to listen on a non-loopback address without --allow-remote."
        )
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit(
            'SparseEngram Studio requires: pip install -e ".[web]"'
        ) from exc
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    service = StudioService(args.data_dir)
    hosts = set(LOCAL_HOSTS) | ({args.host.lower()} if args.allow_remote else set())
    app = create_app(service, allowed_hosts=hosts)
    url = f"http://{'127.0.0.1' if args.host in ('0.0.0.0', '::') else args.host}:{args.port}"
    print(f"SparseEngram Studio: {url}  (data: {service.data_dir})")
    if args.open:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    finally:
        service.close()


if __name__ == "__main__":
    main()
