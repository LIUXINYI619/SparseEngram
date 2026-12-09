"""SparseEngram Studio: service, jobs, versioned memory and HTTP layer (offline)."""

import io
import json
import os
import threading

import pytest
from conftest import (
    ANSWERS,
    CLUE_RULES,
    EXTRACTION,
    P1,
    P2,
    P3,
    P4,
    P5,
    Q_2024,
    Q_CHAIN,
)
from fakes import ScriptedLLM

from sparseengram.encoders import HashingEncoder
from sparseengram.utils.hashing import passage_id_for
from sparseengram.web.documents import DocumentParseError, parse_document, plan_chunks
from sparseengram.web.service import ConflictError, StudioService
from sparseengram.web.settings import StudioSettings, save_settings

FILLER = " ".join(
    ["Routine background notes describe ordinary weekly operations in detail."] * 5
)
CHUNK = 128


def para(text):
    """A paragraph long enough to become its own passage with chunk_tokens=128."""
    return f"{text} {FILLER}"


def doc(*paragraphs):
    return "\n\n".join(para(p) for p in paragraphs)


class FlakyLLM(ScriptedLLM):
    """Extraction fails for passages containing a marker until ``healthy`` is set."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.healthy = False
        self.gate = threading.Event()
        self.gate.set()

    def _scene_engram_extraction(self, user):
        self.gate.wait(10)
        if "UNSTABLE" in user and not self.healthy:
            raise ConnectionError("simulated outage")
        return super()._scene_engram_extraction(user)


def write_settings(data_dir, **sections):
    settings = StudioSettings()
    settings = settings.with_section(
        "encoder", {"provider": "hashing", "name": "hashing", "hashing_dim": 256}
    )
    settings = settings.with_section(
        "address",
        {
            "address_dim": 256,
            "address_sparsity": 16,
            "num_locations": 512,
            "target_activations": 16,
        },
    )
    for name, values in sections.items():
        settings = settings.with_section(name, values)
    os.makedirs(data_dir, exist_ok=True)
    save_settings(os.path.join(data_dir, "settings.json"), settings)


def make_service(data_dir, llm=None, auto_start=True, **sections):
    if not os.path.exists(os.path.join(data_dir, "settings.json")):
        write_settings(data_dir, **sections)
    llm = llm or ScriptedLLM(EXTRACTION, answers=ANSWERS, clue_rules=CLUE_RULES)
    service = StudioService(
        str(data_dir),
        llm_factory=lambda config, key: llm,
        encoder_factory=lambda config: HashingEncoder(dim=config.hashing_encoder_dim),
        auto_start=auto_start,
    )
    if auto_start:
        assert service.jobs.wait_idle(10)
    return service, llm


def upload(service, files, **kwargs):
    outcome = service.upload_documents(
        [(name, text.encode("utf-8")) for name, text in files], **kwargs
    )
    assert not outcome["errors"], outcome["errors"]
    if outcome["job"]:
        job = service.jobs.wait(outcome["job"]["id"], 20)
        assert job["status"] == "succeeded", job
    return outcome


@pytest.fixture
def studio(tmp_path):
    service, llm = make_service(tmp_path / "data")
    yield service, llm
    service.close()


# ====================================================================== documents
def test_parsers_and_chunk_positions():
    parsed = parse_document("notes.txt", "张三在2024年负责项目。".encode("gb18030"))
    assert "张三" in parsed.blocks[0].text and parsed.warnings
    with pytest.raises(DocumentParseError):
        parse_document("scan.exe", b"x")
    long_text = "第一段。\n\n" + "长句" * 400 + "。"
    parsed = parse_document("r.md", long_text.encode())
    chunks = plan_chunks("报告", parsed, 128)
    assert len(chunks) > 3 and all(chunk.tokens <= 128 for chunk in chunks)
    assert all(chunk.content.startswith("报告\n") for chunk in chunks)
    block = parsed.blocks[0].text
    assert all(
        block[c.char_start : c.char_end] == c.content.split("\n", 1)[1] for c in chunks
    )


def test_docx_and_pdf_parsing():
    docx = pytest.importorskip("docx")
    document = docx.Document()
    document.add_paragraph("Project Atlas was commissioned by Orion Logistics.")
    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text, table.rows[0].cells[1].text = "Lead", "Zhang San"
    buffer = io.BytesIO()
    document.save(buffer)
    parsed = parse_document("atlas.docx", buffer.getvalue())
    assert (
        "Orion Logistics" in parsed.blocks[0].text
        and "Lead | Zhang San" in parsed.blocks[0].text
    )

    pytest.importorskip("pypdf")
    content = (
        b"BT /F1 12 Tf 72 720 Td (Orion Logistics is headquartered in Hangzhou.) Tj ET"
    )
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        b"<< /Length %d >>stream\n" % len(content) + content + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = b"%PDF-1.4\n"
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf += b"%d 0 obj\n" % number + body + b"\nendobj\n"
    xref = len(pdf)
    pdf += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objects) + 1)
    pdf += b"".join(b"%010d 00000 n \n" % offset for offset in offsets)
    pdf += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF" % (
        len(objects) + 1,
        xref,
    )
    parsed = parse_document("hq.pdf", pdf)
    assert parsed.page_count == 1 and parsed.blocks[0].page == 1
    assert "Hangzhou" in parsed.blocks[0].text


# ====================================================================== ingestion and questions
def test_upload_ingest_and_answer_with_sources(studio):
    service, llm = studio
    outcome = upload(
        service,
        [("atlas.txt", P1), ("orion.txt", P3), ("hq.txt", P4)],
        auto_ingest=True,
        time_note="2024 年度资料",
    )
    documents = {
        d["title"]: service.repo.get_document(d["id"]) for d in outcome["documents"]
    }
    assert {d["status"] for d in documents.values()} == {"ready"}
    assert (
        documents["atlas"]["stage"] == 1
        and documents["atlas"]["time_note"] == "2024 年度资料"
    )
    report = service.memory_report()
    assert report["engrams"] == 3 and report["version"]["name"] == "v000002"

    reply = service.ask(Q_2024)
    payload = reply["message"]["payload"]
    assert payload["answer"] == "Zhang San"
    top = payload["sources"][0]
    assert (
        top["documents"][0]["title"] == "atlas"
        and top["documents"][0]["time_note"] == "2024 年度资料"
    )
    assert payload["usage"]["by_purpose"]["recognition"]["calls"] >= 1
    assert payload["usage"]["by_purpose"]["answer_generation"]["calls"] == 1
    assert any(
        label["subject"] == "Zhang San" for label in payload["engram_labels"].values()
    )
    history = service.repo.messages(reply["conversation_id"])
    assert [m["role"] for m in history] == ["user", "assistant"]

    recall_only = service.ask(
        Q_CHAIN, conversation_id=reply["conversation_id"], mode="recall"
    )["message"]["payload"]
    assert recall_only["answer"] is None and recall_only["usage"]["total"]["calls"] > 0
    assert "answer_generation" not in recall_only["usage"]["by_purpose"]


def test_stage_is_shared_by_one_upload_and_auto_incremented(studio):
    service, _ = studio
    upload(service, [("a.txt", P1), ("b.txt", P3)], auto_ingest=True)
    upload(service, [("c.txt", P2)], auto_ingest=True)
    stages = {d["title"]: d["stage"] for d in service.list_documents()}
    assert stages == {"a": 1, "b": 1, "c": 2}
    upload(service, [("d.txt", P5)], auto_ingest=True, stage=7)
    assert service.repo.list_documents()[0]["stage"] == 7


def test_shared_passages_survive_deleting_one_document(tmp_path):
    service, _ = make_service(tmp_path / "data", ingestion={"include_title": False})
    try:
        upload(
            service,
            [("first.txt", doc(P1, P3)), ("second.txt", doc(P1, P4))],
            auto_ingest=True,
            chunk_tokens=CHUNK,
        )
        shared = passage_id_for(para(P1))
        first = next(d for d in service.list_documents() if d["title"] == "first")
        job = service.delete_document(first["id"])["job"]
        result = service.jobs.wait(job["id"])
        assert (
            result["status"] == "succeeded"
            and result["result"]["shared_passages_kept"] == 1
        )
        reader = service._reader
        assert reader.fabric.has_passage(shared)
        assert not reader.fabric.has_passage(passage_id_for(para(P3)))
        assert service.repo.get_document(first["id"]) is None
    finally:
        service.close()


def test_replacing_a_document_reuses_unchanged_passages(studio):
    service, llm = studio
    original = upload(
        service, [("atlas.txt", doc(P1, P3))], auto_ingest=True, chunk_tokens=CHUNK
    )["documents"][0]
    assert len(service.repo.chunks(original["id"])) == 2
    calls = llm.count("scene_engram_extraction")
    outcome = service.replace_document(
        original["id"], "atlas-v2.txt", doc(P1, P4).encode(), chunk_tokens=CHUNK
    )
    job = service.jobs.wait(outcome["job"]["id"])
    assert job["status"] == "succeeded" and job["result"]["reused_passages"] == 1, job
    assert (
        llm.count("scene_engram_extraction") == calls + 1
    )  # only the changed paragraph is extracted
    assert service.repo.get_document(original["id"])["status"] == "superseded"
    new = service.repo.get_document(outcome["document"]["id"])
    assert new["status"] == "ready" and new["version"] == 2 and new["title"] == "atlas"
    reader = service._reader
    assert reader.fabric.has_passage(passage_id_for(f"atlas\n{para(P1)}"))
    assert not reader.fabric.has_passage(passage_id_for(f"atlas\n{para(P3)}"))
    assert [d["version"] for d in service.document_detail(new["id"])["versions"]] == [
        2,
        1,
    ]


def test_partial_failure_and_retry(tmp_path):
    llm = FlakyLLM(dict(EXTRACTION, UNSTABLE=EXTRACTION[P5]), answers=ANSWERS)
    service, _ = make_service(tmp_path / "data", llm=llm)
    try:
        document = upload(
            service,
            [("mixed.txt", doc(P1, f"UNSTABLE {P5}"))],
            auto_ingest=True,
            chunk_tokens=CHUNK,
        )["documents"][0]
        record = service.repo.get_document(document["id"])
        assert record["status"] == "partial" and record["report"]["chunks_failed"] == 1
        assert len(service.repo.chunks(document["id"], status="failed")) == 1
        llm.healthy = True
        job = service.jobs.wait(service.retry_document(document["id"])["id"])
        assert job["status"] == "succeeded"
        assert service.repo.get_document(document["id"])["status"] == "ready"
        fabric = service._reader.fabric
        assert any(fabric.engram(e).subject == "Wang Wu" for e in fabric.engram_ids())
    finally:
        service.close()


def test_cancelled_job_keeps_previous_version(tmp_path):
    llm = FlakyLLM(EXTRACTION, answers=ANSWERS)
    service, _ = make_service(tmp_path / "data", llm=llm)
    try:
        before = service.store.current().name
        llm.gate.clear()
        outcome = service.upload_documents(
            [("slow.txt", doc(P1, P3, P4).encode())],
            auto_ingest=True,
            chunk_tokens=CHUNK,
        )
        job_id = outcome["job"]["id"]
        while service.jobs.get(job_id)["status"] != "running":
            pass
        service.jobs.cancel(job_id)
        llm.gate.set()
        assert service.jobs.wait(job_id)["status"] == "cancelled"
        assert service.store.current().name == before
        assert (
            service.repo.get_document(outcome["documents"][0]["id"])["status"]
            == "parsed"
        )
        assert len(os.listdir(service.store.versions_dir)) == 1
    finally:
        llm.gate.set()
        service.close()


def test_restart_discards_unfinished_version_and_restores_documents(tmp_path):
    data = tmp_path / "data"
    service, _ = make_service(data)
    document = upload(service, [("atlas.txt", P1)])["documents"][0]
    service.repo.update_document(document["id"], status="ingesting")
    job = service.repo.create_job("ingest", "写入", {"document_ids": [document["id"]]})
    service.repo.update_job(job["id"], status="running")
    leftover = service.store.begin()
    service.close()

    restarted, _ = make_service(data)
    try:
        assert not os.path.exists(leftover.path)
        assert any("unfinished" in note for note in restarted.notices)
        assert any("完了していませんでした" in note for note in restarted.notices)
        assert restarted.repo.get_document(document["id"])["status"] == "parsed"
        assert restarted.repo.get_job(job["id"])["status"] == "interrupted"
    finally:
        restarted.close()


def test_corrupted_current_version_falls_back(tmp_path):
    data = tmp_path / "data"
    service, _ = make_service(data)
    upload(service, [("atlas.txt", P1)], auto_ingest=True)
    current = service.store.current()
    service.close()
    with open(
        os.path.join(current.path, "fabric", "conceptual_context.json"),
        "a",
        encoding="utf-8",
    ) as handle:
        handle.write(" ")
    restarted, _ = make_service(data)
    try:
        assert restarted.store.current().name != current.name
        assert any("failed verification" in note for note in restarted.notices)
    finally:
        restarted.close()


def test_encoder_change_requires_reencoding_without_new_extraction(studio):
    service, llm = studio
    upload(service, [("atlas.txt", P1), ("orion.txt", P3)], auto_ingest=True)
    with pytest.raises(ConflictError):
        service.update_settings("encoder", {"hashing_dim": 128})
    calls = llm.count("scene_engram_extraction")
    job = service.jobs.wait(service.reencode_memory({"hashing_dim": 128})["id"])
    assert job["status"] == "succeeded", job
    assert llm.count("scene_engram_extraction") == calls
    assert service.settings.encoder.hashing_dim == 128
    assert service._reader.fabric.context.dim == 128
    assert service.ask(Q_2024)["message"]["payload"]["answer"] == "Zhang San"


def test_runtime_encoder_and_retrieval_settings_apply_without_rebuild(studio):
    service, _ = studio
    upload(service, [("atlas.txt", P1)], auto_ingest=True)
    version = service.store.current().name
    service.update_settings("encoder", {"batch_size": 4, "device": "cpu"})
    assert service.jobs.wait_idle(10) and service.encoder.loaded
    service.update_settings("retrieval", {"max_recall_rounds": 1})
    assert service._reader.config.max_recall_rounds == 1
    assert service.store.current().name == version


def test_rebuild_address_index_job(studio):
    service, _ = studio
    upload(service, [("atlas.txt", P1), ("orion.txt", P3)], auto_ingest=True)
    job = service.jobs.wait(
        service.rebuild_index({"num_locations": 256, "activation_radius": 12})["id"]
    )
    assert job["status"] == "succeeded", job
    assert service._reader.sdm.num_locations == 256 and service._reader.radius == 12
    assert service.settings.address.num_locations == 256
    with pytest.raises(ConflictError):
        service.update_settings("address", {"num_locations": 128})


def test_llm_connection_test_and_unconfigured_model(tmp_path):
    service, _ = make_service(tmp_path / "data")
    try:
        result = service.test_llm()
        assert result["extraction"]["ok"] and result["extraction"]["engrams"]
        assert result["json_ok"] is False  # the scripted model does not echo the nonce
    finally:
        service.close()

    def failing_factory(config, key):
        raise EnvironmentError("Set OPENAI_API_KEY")

    write_settings(tmp_path / "other")
    unconfigured = StudioService(
        str(tmp_path / "other"),
        llm_factory=failing_factory,
        encoder_factory=lambda c: HashingEncoder(dim=c.hashing_encoder_dim),
    )
    try:
        assert unconfigured.jobs.wait_idle(10)
        status = unconfigured.status()
        assert (
            status["llm"]["available"] is False
            and "OPENAI_API_KEY" in status["llm"]["reason"]
        )
        assert status["encoder"]["state"] == "ready"
    finally:
        unconfigured.close()


def test_memory_exploration(studio):
    service, _ = studio
    upload(service, [("atlas.txt", doc(P1, P2))], auto_ingest=True, chunk_tokens=CHUNK)
    listing = service.list_engrams(query="zhang")
    assert listing["total"] == 2
    assert service.list_engrams(scene="without")["total"] == 0
    engram_id = listing["items"][0]["id"]
    detail = service.engram_detail(engram_id)
    assert detail["evidence"][0]["documents"][0]["title"] == "atlas"
    assert detail["activated_count"] >= 0 and isinstance(detail["neighbours"], list)
    assert service.versions()[0]["current"] is True
    comparison = service.compare_variants(Q_2024, ["full", "no_sdm"])
    assert [item["variant"] for item in comparison["results"]] == ["full", "no_sdm"]


# ====================================================================== HTTP layer
def test_http_api_and_security(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sparseengram.web.app import create_app

    service, _ = make_service(tmp_path / "data")
    try:
        client = TestClient(create_app(service), base_url="http://127.0.0.1:8765")
        headers = {"x-sparseengram-client": "studio"}
        assert client.get("/").status_code == 200
        assert client.get("/static/js/main.js").status_code == 200
        assert client.get("/api/status").json()["encoder"]["state"] == "ready"
        assert (
            client.get("/api/status", headers={"host": "evil.example"}).status_code
            == 403
        )
        assert client.post("/api/chat", json={"question": "x"}).status_code == 403

        files = [("files", ("atlas.txt", P1.encode(), "text/plain"))]
        response = client.post(
            "/api/documents",
            files=files,
            data={"auto_ingest": "true", "stage": "auto"},
            headers=headers,
        )
        assert response.status_code == 200, response.text
        job = service.jobs.wait(response.json()["job"]["id"])
        assert job["status"] == "succeeded"
        answer = client.post(
            "/api/chat", json={"question": Q_2024}, headers=headers
        ).json()
        assert answer["message"]["payload"]["answer"] == "Zhang San"
        assert client.get("/api/memory/report").json()["engrams"] == 1
        saved = client.put(
            "/api/settings/llm",
            json={"values": {"name": "scripted"}, "api_key": "sk-secret"},
            headers=headers,
        ).json()
        assert saved["llm"][
            "api_key_source"
        ] == "browser" and "sk-secret" not in json.dumps(saved)
        assert "sk-secret" not in json.dumps(client.get("/api/status").json())
        assert (
            client.put(
                "/api/settings/address",
                json={"values": {"num_locations": 9}},
                headers=headers,
            ).status_code
            == 409
        )
        assert client.get("/api/documents/doc_missing").status_code == 404
    finally:
        service.close()
