"""Sparse associative recall (Section 3.6).

Accepted clues keep their own addresses; their activated locations form U(q).
Support scores (Equation 7) are computed for every identifier stored in U(q),
so related engrams outside the initial candidate pool can become available.
The highest-support engrams supply their linked passages through P_i; a passage
supported by several engrams receives their largest support score.
"""

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..memory.memory_fabric import DualLayerMemoryFabric
from ..memory.sparse_distributed_memory import SparseDistributedMemory

PassageScores = Dict[str, Tuple[float, Optional[str]]]


@dataclass
class AssociativeRecallOutput:
    activated_locations: List[int] = field(default_factory=list)
    engram_support: List[Tuple[str, float]] = field(default_factory=list)
    passage_scores: PassageScores = field(default_factory=dict)


class SparseAssociativeRecall:
    def __init__(
        self,
        sdm: SparseDistributedMemory,
        fabric: DualLayerMemoryFabric,
        top_engrams: int,
    ) -> None:
        self.sdm = sdm
        self.fabric = fabric
        self.top_engrams = top_engrams

    def recall(
        self, clue_ids: Sequence[str], semantic_of: Callable[[str], float]
    ) -> AssociativeRecallOutput:
        locations = self.sdm.union_activation(clue_ids)
        if not locations:
            return AssociativeRecallOutput()
        support = self.sdm.support_scores(locations)
        # Ties: original semantic score, then deterministic identifier order.
        ranked = sorted(
            support.items(), key=lambda item: (-item[1], -semantic_of(item[0]), item[0])
        )
        top = ranked[: self.top_engrams]
        return AssociativeRecallOutput(
            activated_locations=locations,
            engram_support=ranked,
            passage_scores=self._passages(top),
        )

    def direct(
        self, clue_ids: Sequence[str], score_of: Callable[[str], float]
    ) -> PassageScores:
        """Variant without distributed memory: recognized engrams access the evidence layer directly."""
        return self._passages(
            [(engram_id, score_of(engram_id)) for engram_id in clue_ids]
        )

    def _passages(self, scored_engrams: Sequence[Tuple[str, float]]) -> PassageScores:
        passages: PassageScores = {}
        for engram_id, score in scored_engrams:
            for passage_id in self.fabric.passages_of(engram_id):
                if passage_id not in passages or score > passages[passage_id][0]:
                    passages[passage_id] = (float(score), engram_id)
        return passages
