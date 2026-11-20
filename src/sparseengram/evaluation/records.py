"""Failure attribution for the evaluation record (Appendix B, Section 6.3).

The first stage at which annotated evidence disappears identifies the
mechanism requiring correction:

* ``extraction``       - a missing gold passage produced no engram;
* ``missing_candidate`` - none of its engrams entered any candidate pool;
* ``recognition``      - candidates were present but none was recognized;
* ``empty_activation`` - recognized gold engrams have empty activation sets;
* ``distributed_recall`` - recognized, but recall did not pool the passage;
* ``interference``     - pooled, but displaced from the evidence budget;
* ``answer_generation`` - all gold evidence selected, answer still wrong.
"""

from typing import Optional, Sequence

from ..data_types import RecallTrace
from ..memory.memory_fabric import DualLayerMemoryFabric
from ..memory.sparse_distributed_memory import SparseDistributedMemory

FAILURE_STAGES = (
    "extraction",
    "missing_candidate",
    "recognition",
    "empty_activation",
    "distributed_recall",
    "interference",
    "answer_generation",
)


def diagnose_failure(
    trace: RecallTrace,
    gold_passage_ids: Sequence[str],
    answer_correct: Optional[bool],
    fabric: DualLayerMemoryFabric,
    sdm: Optional[SparseDistributedMemory] = None,
) -> Optional[str]:
    gold = set(gold_passage_ids)
    selected = set(trace.selected_passage_ids)
    missing = gold - selected
    if not missing:
        return "answer_generation" if answer_correct is False else None
    if missing & set(trace.pooled_passages):
        return "interference"
    gold_engrams = {
        engram_id
        for passage_id in missing
        for engram_id in fabric.engrams_of(passage_id)
    }
    if not gold_engrams:
        return "extraction"
    candidates = {
        engram_id
        for round_trace in trace.rounds
        for engram_id in round_trace.candidate_pool
    }
    if not gold_engrams & candidates:
        return "missing_candidate"
    recognized = {
        engram_id
        for round_trace in trace.rounds
        for engram_id in round_trace.recognized
    }
    recognized_gold = gold_engrams & recognized
    if not recognized_gold:
        return "recognition"
    if sdm is not None and all(
        engram_id in sdm.coverage_failures for engram_id in recognized_gold
    ):
        return "empty_activation"
    return "distributed_recall"
