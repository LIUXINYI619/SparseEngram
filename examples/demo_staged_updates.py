"""Stage-wise knowledge updates with the primary two-by-two comparison.

After each stage, questions whose evidence has arrived are evaluated again;
earlier-fact retention and new-fact uptake are reported separately.
"""

import json

from _shared import ANSWERS, QUESTIONS, STAGES

from sparseengram import PRIMARY_DESIGN, SparseEngram
from sparseengram.evaluation import assign_evidence_stages, run_staged_evaluation

GOLD_DOCS = [
    [STAGES[1][0]],
    [STAGES[2][0]],
    [STAGES[1][0], STAGES[2][0]],
    [STAGES[1][0], STAGES[1][1]],
    [STAGES[2][0], STAGES[3][0]],
]

if __name__ == "__main__":
    doc_stage = {doc: stage for stage, docs in STAGES.items() for doc in docs}
    questions = assign_evidence_stages(
        [
            {"question": q, "answers": a, "gold_docs": g}
            for q, a, g in zip(QUESTIONS, ANSWERS, GOLD_DOCS)
        ],
        doc_stage,
    )
    with SparseEngram(
        save_dir="outputs/demo_staged",
        llm_name="gpt-4o-mini",
        encoder_name="text-embedding-3-small",
    ) as engram:
        report = run_staged_evaluation(
            engram,
            STAGES,
            questions,
            variants=[None if name == "full" else name for name in PRIMARY_DESIGN],
            keep_records=False,
        )
    for stage in report["stages"]:
        print(
            f"\n=== after stage {stage['stage']} ({stage['eligible_questions']} questions) ==="
        )
        for variant, payload in stage["variants"].items():
            summary = payload["summary"]
            retention = summary["earlier_fact_retention"].get("ExactMatch")
            uptake = summary["new_fact_uptake"].get("ExactMatch")
            print(
                f"{variant:>11}: EM={summary['all'].get('ExactMatch')}  retention={retention}  uptake={uptake}  calls={payload['model_calls']}"
            )
    print(json.dumps(report["stages"][-1]["memory"], indent=2))
