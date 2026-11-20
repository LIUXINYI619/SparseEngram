"""Stage-wise knowledge updates (Section 4.1).

Materials arrive in stages. After each stage, every question whose evidence has
arrived is evaluated again. Earlier-fact retention (evidence from an earlier
stage) and new-fact uptake (evidence from the current stage) are reported
separately so that an average cannot conceal deterioration in one group.
"""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .metrics import summarize_results


@dataclass
class StagedQuestion:
    question: str
    answers: List[str]
    gold_docs: List[str]
    evidence_stage: int
    metadata: Dict[str, Any] = field(default_factory=dict)


def assign_evidence_stages(
    questions: Sequence[dict], doc_stage: Dict[str, int]
) -> List[StagedQuestion]:
    """``questions`` items carry ``question``, ``answers`` and ``gold_docs`` (texts)."""
    staged = []
    for item in questions:
        stages = [doc_stage[doc] for doc in item["gold_docs"] if doc in doc_stage]
        if not stages:
            continue
        staged.append(
            StagedQuestion(
                question=item["question"],
                answers=list(item["answers"]),
                gold_docs=list(item["gold_docs"]),
                evidence_stage=max(stages),
                metadata={
                    key: value
                    for key, value in item.items()
                    if key not in {"question", "answers", "gold_docs"}
                },
            )
        )
    return staged


def _group_summaries(results, staged_questions, stage) -> Dict[str, Dict[str, float]]:
    earlier = [
        result
        for result, item in zip(results, staged_questions)
        if item.evidence_stage < stage
    ]
    new = [
        result
        for result, item in zip(results, staged_questions)
        if item.evidence_stage == stage
    ]
    summaries = {
        "all": summarize_results(results),
        "earlier_fact_retention": summarize_results(earlier),
        "new_fact_uptake": summarize_results(new),
    }
    by_group: Dict[str, list] = {}
    for result, item in zip(results, staged_questions):
        for key in ("task_family", "cue_group"):
            if key in item.metadata:
                by_group.setdefault(f"{key}={item.metadata[key]}", []).append(result)
    summaries.update(
        {name: summarize_results(group) for name, group in sorted(by_group.items())}
    )
    return summaries


def run_staged_evaluation(
    engram,
    stage_docs: Dict[int, List[str]],
    questions: Sequence[StagedQuestion],
    variants: Sequence[Optional[str]] = (None,),
    generate_answers: bool = True,
    keep_records: bool = True,
) -> Dict[str, Any]:
    """Ingest stage by stage and evaluate every eligible question after each stage.

    With ``keep_records`` every question's evaluation record (Appendix B) is kept
    per stage and variant, without passage texts.
    """
    report: Dict[str, Any] = {"stages": []}
    for stage in sorted(stage_docs):
        ingestion = engram.ingest(stage_docs[stage], stage=stage)
        eligible = [item for item in questions if item.evidence_stage <= stage]
        entry: Dict[str, Any] = {
            "stage": stage,
            "ingestion": ingestion.to_dict(),
            "memory": engram.memory_report(),
            "eligible_questions": len(eligible),
            "variants": {},
        }
        for variant in variants:
            if not eligible:
                continue
            calls_before = engram.usage_summary()["total"]["calls"]
            started = time.perf_counter()
            kwargs = dict(
                gold_docs=[item.gold_docs for item in eligible], variant=variant
            )
            if generate_answers:
                run = engram.answer(
                    [item.question for item in eligible],
                    gold_answers=[item.answers for item in eligible],
                    **kwargs,
                )
            else:
                run = engram.recall([item.question for item in eligible], **kwargs)
            entry["variants"][variant or "full"] = {
                "summary": _group_summaries(run.results, eligible, stage),
                "retrieval_metrics": run.retrieval_metrics,
                "qa_metrics": run.qa_metrics,
                "seconds": time.perf_counter() - started,
                "model_calls": engram.usage_summary()["total"]["calls"] - calls_before,
            }
            if keep_records:
                records = run.to_dict(include_passages=False)["results"]
                for record, item in zip(records, eligible):
                    record["evidence_stage"] = item.evidence_stage
                    record["metadata"] = item.metadata
                entry["variants"][variant or "full"]["records"] = records
        report["stages"].append(entry)
    return report
