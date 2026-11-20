"""Question-dependent retrieval (Figure 1, lower row).

For every round: contextual cue priming -> semantic selection -> recognition ->
sparse associative recall -> pooled supporting materials. Further rounds use
clues grounded in retrieved evidence; the original question and its scene
restrictions are carried into every round, and retrieval stops when no new
supporting material is obtained or the round limit is reached.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ..config import EngramConfig
from ..data_types import ContextualCues, RecallTrace, RoundTrace, SceneItem
from ..encoders.base import BaseEncoder
from ..memory.memory_fabric import DualLayerMemoryFabric
from .associative_recall import SparseAssociativeRecall
from .clue_extraction import Clue, ClueExtractor
from .cue_priming import ContextualCuePriming, SceneCompatibility, rank_indices
from .evidence_pool import EvidenceEntry, EvidencePool

TRACE_SUPPORT_LIMIT = 20


@dataclass
class MemorySnapshot:
    """Dense matrices of both layers, rebuilt whenever memory changes."""

    engram_ids: List[str]
    engram_index: Dict[str, int]
    engram_matrix: np.ndarray
    scenes: List[SceneItem]
    tie_rank: np.ndarray
    passage_ids: List[str]
    passage_matrix: np.ndarray

    @classmethod
    def build(cls, fabric: DualLayerMemoryFabric) -> "MemorySnapshot":
        engram_ids = fabric.engram_ids()
        sorted_ids = sorted(engram_ids)
        order = {engram_id: position for position, engram_id in enumerate(sorted_ids)}
        return cls(
            engram_ids=engram_ids,
            engram_index={
                engram_id: position for position, engram_id in enumerate(engram_ids)
            },
            engram_matrix=fabric.context.matrix(),
            scenes=[
                SceneItem.from_mapping(fabric.engram_payload(engram_id).get("scene"))
                for engram_id in engram_ids
            ],
            tie_rank=np.asarray(
                [order[engram_id] for engram_id in engram_ids], dtype=np.int64
            ),
            passage_ids=fabric.passage_ids(),
            passage_matrix=fabric.evidence.matrix(),
        )


def compose_round_query(question: str, clues: Sequence[Clue]) -> str:
    if not clues:
        return question
    return f"{question}\nClues: " + "; ".join(clue.text for clue in clues)


class RecallPipeline:
    def __init__(
        self,
        *,
        config: EngramConfig,
        encoder: BaseEncoder,
        fabric: DualLayerMemoryFabric,
        snapshot: MemorySnapshot,
        cue_preparer,
        priming: ContextualCuePriming,
        recognizer,
        clue_extractor: ClueExtractor,
        associative_recall: SparseAssociativeRecall,
    ) -> None:
        self.config = config
        self.encoder = encoder
        self.fabric = fabric
        self.snapshot = snapshot
        self.cue_preparer = cue_preparer
        self.priming = priming
        self.compatibility: SceneCompatibility = priming.compatibility
        self.recognizer = recognizer
        self.clue_extractor = clue_extractor
        self.associative_recall = associative_recall

    # ------------------------------------------------------------------ public
    def run(
        self, question: str, question_vector: Optional[np.ndarray] = None
    ) -> Tuple[List[EvidenceEntry], RecallTrace, ContextualCues]:
        cues = self.cue_preparer.prepare(question)
        trace = RecallTrace(
            question=question,
            memory_stage=self.fabric.latest_stage,
            cues=cues.to_dict(),
        )
        pool = EvidencePool()
        clues: List[Clue] = []
        stop_reason = "round_limit"

        for round_index in range(1, self.config.max_recall_rounds + 1):
            query_text = compose_round_query(question, clues)
            if round_index == 1 and question_vector is not None:
                vector = question_vector
            else:
                vector = self.encoder.encode([query_text], purpose="query")[0]
            round_trace = RoundTrace(
                index=round_index,
                query_text=query_text,
                clues=[clue.text for clue in clues],
            )
            passage_semantic = self._passage_semantic(vector)

            passage_scores, origin = self._recall_round(
                question, cues, clues, vector, round_trace
            )
            if not passage_scores:
                round_trace.used_fallback = True
                origin = "fallback"
                ranked = sorted(
                    passage_semantic.items(), key=lambda item: (-item[1], item[0])
                )[: self.config.fallback_top_k]
                passage_scores = {
                    passage_id: (score, None) for passage_id, score in ranked
                }

            round_trace.new_passages = pool.merge(
                passage_scores, passage_semantic, origin, round_index
            )
            trace.rounds.append(round_trace)
            if not round_trace.new_passages:
                stop_reason = "no_new_material"
                break
            if round_index == self.config.max_recall_rounds:
                stop_reason = "round_limit"
                break
            materials = [
                (entry.passage_id, self.fabric.passage_text(entry.passage_id))
                for entry in self._select(pool)
            ]
            clue_output = self.clue_extractor.extract(
                question, cues, materials, clues, round_index
            )
            if clue_output.error:
                stop_reason = "clue_error"
                break
            if clue_output.sufficient:
                stop_reason = "sufficient"
                break
            if not clue_output.clues:
                stop_reason = "no_new_clues"
                break
            clues.extend(clue_output.clues)

        selected = self._select(pool)
        trace.pooled_passages = [entry.passage_id for entry in pool.ranked()]
        trace.selected_passage_ids = [entry.passage_id for entry in selected]
        trace.stop_reason = stop_reason
        if cues.conditions:
            trace.selected_scene_labels = {
                entry.passage_id: self._scene_label(entry, cues) for entry in selected
            }
        return selected, trace, cues

    # ------------------------------------------------------------------ one round
    def _recall_round(
        self,
        question: str,
        cues: ContextualCues,
        clues: List[Clue],
        vector: np.ndarray,
        round_trace: RoundTrace,
    ):
        snapshot = self.snapshot
        if not snapshot.engram_ids:
            round_trace.sparse_recall_available = False
            return {}, None

        semantic = snapshot.engram_matrix @ vector
        primed = (
            self.priming.prime(semantic, snapshot.scenes, cues)
            if self.config.enable_cue_priming
            else np.asarray(semantic, dtype=np.float64)
        )
        pool_indices = self.priming.candidate_pool(
            semantic, primed, snapshot.tie_rank, self.config.candidate_budget
        )
        budget = len(pool_indices)
        round_trace.semantic_rank = [
            snapshot.engram_ids[i]
            for i in rank_indices(semantic, snapshot.tie_rank)[:budget]
        ]
        round_trace.primed_rank = [
            snapshot.engram_ids[i]
            for i in rank_indices(primed, snapshot.tie_rank)[:budget]
        ]
        round_trace.candidate_pool = [snapshot.engram_ids[i] for i in pool_indices]

        candidates = [
            (engram_id, self.fabric.engram(engram_id))
            for engram_id in round_trace.candidate_pool
        ]
        recognition = self.recognizer.recognize(
            question, cues, [clue.text for clue in clues], candidates
        )
        round_trace.recognized = list(recognition.selected)
        round_trace.conflicts = list(recognition.conflicts)
        round_trace.recognition_error = recognition.error
        accepted = recognition.selected
        if not accepted:
            round_trace.sparse_recall_available = False
            return {}, None

        semantic_of = self._lookup(semantic)
        if not self.config.enable_sparse_memory:
            round_trace.sparse_recall_available = False
            return (
                self.associative_recall.direct(accepted, self._lookup(primed)),
                "direct",
            )

        output = self.associative_recall.recall(accepted, semantic_of)
        round_trace.activated_locations = output.activated_locations
        round_trace.support_scores = {
            engram_id: round(score, 6)
            for engram_id, score in output.engram_support[:TRACE_SUPPORT_LIMIT]
        }
        if not output.activated_locations:
            round_trace.sparse_recall_available = False
            return {}, None
        return output.passage_scores, "distributed"

    # ------------------------------------------------------------------ helpers
    def _lookup(self, scores: np.ndarray) -> Callable[[str], float]:
        index = self.snapshot.engram_index

        def lookup(engram_id: str) -> float:
            position = index.get(engram_id)
            return float(scores[position]) if position is not None else float("-inf")

        return lookup

    def _passage_semantic(self, vector: np.ndarray) -> Dict[str, float]:
        if not self.snapshot.passage_ids:
            return {}
        scores = self.snapshot.passage_matrix @ vector
        return {
            passage_id: float(score)
            for passage_id, score in zip(self.snapshot.passage_ids, scores)
        }

    def _select(self, pool: EvidencePool) -> List[EvidenceEntry]:
        return pool.select(
            text_of=self.fabric.passage_text,
            token_budget=self.config.evidence_token_budget,
            max_passages=self.config.max_evidence_passages,
            order_of=lambda passage_id: self.fabric.passage(passage_id)["order"],
            source_order=self.config.present_in_source_order,
        )

    def _scene_label(self, entry: EvidenceEntry, cues: ContextualCues) -> str:
        engram_ids = (
            [entry.via_engram]
            if entry.via_engram
            else self.fabric.engrams_of(entry.passage_id)
        )
        labels = [
            self.compatibility.classify(cues, self.fabric.engram(engram_id).scene)
            for engram_id in engram_ids
            if self.fabric.has_engram(engram_id)
        ]
        if "compatible" in labels:
            return "compatible"
        if labels and all(label == "incompatible" for label in labels):
            return "incompatible"
        return "unspecified"
