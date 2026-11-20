"""Deduplicated passage pool accumulated across recall rounds (Section 3.7).

Each passage keeps the largest score it receives, with the semantic score used
for ties. Passages from an ordinary semantic fallback rank after passages with
positive distributed (or direct) support. The final evidence set is selected
from this pooled ordering under one total token allowance.
"""

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

from ..utils.text import approx_token_count

SUPPORTED_TIER = 0
FALLBACK_TIER = 1
ORIGIN_TIERS = {
    "distributed": SUPPORTED_TIER,
    "direct": SUPPORTED_TIER,
    "fallback": FALLBACK_TIER,
}


@dataclass
class EvidenceEntry:
    passage_id: str
    score: float
    semantic: float
    origin: str
    tier: int
    round_index: int
    via_engram: Optional[str] = None


class EvidencePool:
    def __init__(self) -> None:
        self._entries: Dict[str, EvidenceEntry] = {}

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, passage_id: str) -> bool:
        return passage_id in self._entries

    def merge(
        self,
        scores: Dict[str, Tuple[float, Optional[str]]],
        semantic: Dict[str, float],
        origin: str,
        round_index: int,
    ) -> List[str]:
        """Add one round's passages; returns the identifiers that were not pooled before."""
        tier = ORIGIN_TIERS[origin]
        new_ids = []
        for passage_id, (score, via_engram) in scores.items():
            semantic_score = float(semantic.get(passage_id, 0.0))
            existing = self._entries.get(passage_id)
            if existing is None:
                self._entries[passage_id] = EvidenceEntry(
                    passage_id,
                    float(score),
                    semantic_score,
                    origin,
                    tier,
                    round_index,
                    via_engram,
                )
                new_ids.append(passage_id)
                continue
            existing.semantic = max(existing.semantic, semantic_score)
            if tier < existing.tier or (
                tier == existing.tier and score > existing.score
            ):
                existing.score, existing.origin, existing.tier, existing.via_engram = (
                    float(score),
                    origin,
                    tier,
                    via_engram,
                )
        return new_ids

    def ranked(self) -> List[EvidenceEntry]:
        return sorted(
            self._entries.values(),
            key=lambda entry: (
                entry.tier,
                -entry.score,
                -entry.semantic,
                entry.passage_id,
            ),
        )

    def select(
        self,
        text_of: Callable[[str], str],
        token_budget: int,
        max_passages: int,
        order_of: Optional[Callable[[str], int]] = None,
        source_order: bool = False,
        token_counter: Callable[[str], int] = approx_token_count,
    ) -> List[EvidenceEntry]:
        """Greedy selection in pooled order under one token allowance.

        The top-ranked passage is always kept, even if it alone exceeds the budget.
        """
        selected: List[EvidenceEntry] = []
        used = 0
        for entry in self.ranked():
            if len(selected) >= max_passages:
                break
            cost = token_counter(text_of(entry.passage_id))
            if selected and used + cost > token_budget:
                continue
            selected.append(entry)
            used += cost
        if source_order and order_of is not None:
            selected.sort(key=lambda entry: order_of(entry.passage_id))
        return selected
