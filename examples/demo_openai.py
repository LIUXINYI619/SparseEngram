"""Minimal workflow with OpenAI models. Requires OPENAI_API_KEY and `pip install openai`."""

from _shared import ANSWERS, QUESTIONS, STAGES, print_run

from sparseengram import SparseEngram

if __name__ == "__main__":
    with SparseEngram(
        save_dir="outputs/demo_openai",
        llm_name="gpt-4o-mini",
        encoder_name="text-embedding-3-small",
    ) as engram:
        for stage, docs in STAGES.items():
            report = engram.ingest(docs, stage=stage)
            print(
                f"stage {stage}: +{report.new_engrams} engrams, +{report.new_evidence_links} links, coverage failures={len(report.coverage_failures)}"
            )
        run = engram.answer(QUESTIONS, gold_answers=ANSWERS)
        print_run(run)
        print("\nMemory:", engram.memory_report())
        print("Conflicts:", engram.find_conflicts())
        print("Model usage:", engram.usage_summary()["total"])
