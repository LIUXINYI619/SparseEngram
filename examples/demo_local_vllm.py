"""Local deployment: an OpenAI-compatible chat server (e.g. `vllm serve Qwen/Qwen2.5-7B-Instruct --port 8000`)
plus a local sentence-transformers encoder (`pip install sentence-transformers`)."""

from _shared import ANSWERS, QUESTIONS, STAGES, print_run

from sparseengram import EngramConfig, SparseEngram

if __name__ == "__main__":
    config = EngramConfig(
        save_dir="outputs/demo_local",
        llm_name="Qwen/Qwen2.5-7B-Instruct",
        llm_base_url="http://localhost:8000/v1",
        encoder_name="Transformers/BAAI/bge-m3",
        llm_json_mode=True,
    )
    with SparseEngram(config) as engram:
        for stage, docs in STAGES.items():
            engram.ingest(docs, stage=stage)
        print_run(engram.answer(QUESTIONS, gold_answers=ANSWERS))
