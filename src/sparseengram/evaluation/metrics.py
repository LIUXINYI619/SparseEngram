"""Metrics of Section 4.3.

* exact agreement and token-level precision/recall/F1 for short answers;
* retrieval recall within the fixed evidence budget and Recall@k over the pool;
* complete-chain recovery (every annotated supporting passage recovered);
* scene discrimination with separate compatible / incompatible / unspecified
  rates (unspecified is not counted as wrong);
* a lexical proxy for the source-supported answer rate.
"""

from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from ..data_types import RecallResult
from ..utils.text import answer_tokens, normalize_answer

UNKNOWN_ANSWERS = {
    "unknown",
    "not known",
    "cannot be determined",
    "insufficient information",
    "未知",
    "无法确定",
}


def exact_match(gold_answers: Sequence[str], prediction: str) -> float:
    predicted = normalize_answer(prediction)
    return float(any(normalize_answer(gold) == predicted for gold in gold_answers))


def _f1(gold: str, prediction: str) -> Tuple[float, float, float]:
    gold_tokens, predicted_tokens = answer_tokens(gold), answer_tokens(prediction)
    common = Counter(gold_tokens) & Counter(predicted_tokens)
    overlap = sum(common.values())
    if overlap == 0:
        return 0.0, 0.0, 0.0
    precision = overlap / len(predicted_tokens)
    recall = overlap / len(gold_tokens)
    return precision, recall, 2 * precision * recall / (precision + recall)


def token_scores(gold_answers: Sequence[str], prediction: str) -> Dict[str, float]:
    """Token precision, recall and F1 against the best-matching gold answer."""
    best = max(
        (_f1(gold, prediction or "") for gold in gold_answers),
        key=lambda triple: triple[2],
        default=(0.0, 0.0, 0.0),
    )
    return {"Precision": best[0], "Recall": best[1], "F1": best[2]}


def qa_scores(
    gold_answers: Sequence[Sequence[str]], predictions: Sequence[str]
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    if len(gold_answers) != len(predictions):
        raise ValueError("gold_answers and predictions must have the same length.")
    per_example = []
    for golds, prediction in zip(gold_answers, predictions):
        scores = {"ExactMatch": exact_match(golds, prediction or "")}
        scores.update(token_scores(golds, prediction or ""))
        per_example.append(scores)
    return _average(per_example), per_example


def recall_at_k(
    gold_ids: Sequence[Sequence[str]],
    ranked_ids: Sequence[Sequence[str]],
    k_list: Iterable[int],
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    k_list = sorted(set(k_list))
    per_example = []
    for gold, ranked in zip(gold_ids, ranked_ids):
        gold = set(gold)
        per_example.append(
            {
                f"Recall@{k}": (
                    (len(gold & set(ranked[:k])) / len(gold)) if gold else 0.0
                )
                for k in k_list
            }
        )
    return _average(per_example), per_example


def budget_recall(gold_ids: Sequence[str], selected_ids: Sequence[str]) -> float:
    gold = set(gold_ids)
    return len(gold & set(selected_ids)) / len(gold) if gold else 0.0


def complete_chain(gold_ids: Sequence[str], selected_ids: Sequence[str]) -> float:
    gold = set(gold_ids)
    return float(bool(gold) and gold <= set(selected_ids))


def is_source_supported(answer: Optional[str], passages: Sequence[str]) -> bool:
    """Lexical proxy: the normalised answer occurs in the selected materials."""
    normalized = normalize_answer(answer)
    if not normalized or normalized in UNKNOWN_ANSWERS:
        return False
    return normalized in normalize_answer(" ".join(passages))


def scene_discrimination(results: Sequence[RecallResult]) -> Dict[str, float]:
    labels = [
        label
        for result in results
        for label in result.trace.selected_scene_labels.values()
    ]
    questions = sum(1 for result in results if result.trace.selected_scene_labels)
    if not labels:
        return {"questions_with_scene_cues": questions, "selected_passages": 0}
    counts = Counter(labels)
    return {
        "questions_with_scene_cues": questions,
        "selected_passages": len(labels),
        "compatible_rate": counts["compatible"] / len(labels),
        "incompatible_rate": counts["incompatible"] / len(labels),
        "unspecified_rate": counts["unspecified"] / len(labels),
    }


def summarize_results(results: Sequence[RecallResult]) -> Dict[str, float]:
    """Average every per-question metric stored on the results."""
    rows = [result.metrics for result in results if result.metrics]
    summary = _average(rows) if rows else {}
    summary["questions"] = len(results)
    if results:
        summary["mean_rounds"] = float(
            np.mean([result.trace.round_count for result in results])
        )
        summary["mean_latency_seconds"] = float(
            np.mean([result.trace.latency_seconds for result in results])
        )
        summary["fallback_rate"] = float(
            np.mean(
                [
                    any(r.used_fallback for r in result.trace.rounds)
                    for result in results
                ]
            )
        )
    failures = Counter(
        result.trace.failure_stage for result in results if result.trace.failure_stage
    )
    if failures:
        summary["failure_stages"] = dict(failures)
    return summary


def _average(rows: Sequence[Dict[str, float]]) -> Dict[str, float]:
    if not rows:
        return {}
    keys = sorted(
        {key for row in rows for key in row if isinstance(row[key], (int, float))}
    )
    return {
        key: round(float(np.mean([row[key] for row in rows if key in row])), 4)
        for key in keys
    }
