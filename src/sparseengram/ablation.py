"""Comparisons and ablations (Section 4.2).

The primary comparison is a two-by-two design over contextual cue priming and
sparse distributed memory. Further ablations remove recognition, restrict
retrieval to one round, or remove the scene item. All variants share the same
language model, encoder, materials and final evidence-token allowance.

Retrieval-time variants run on the same stored memory. ``no_scene`` changes
what is stored, so it needs its own memory (``apply_variant`` returns a
configuration for a separate :class:`SparseEngram` instance).
"""

from dataclasses import replace
from typing import Dict, Tuple

from .config import EngramConfig

RETRIEVAL_VARIANTS: Dict[str, Dict[str, object]] = {
    "full": {},
    "no_priming": {"enable_cue_priming": False},
    "no_sdm": {"enable_sparse_memory": False},
    "neither": {"enable_cue_priming": False, "enable_sparse_memory": False},
    "no_recognition": {"enable_recognition": False},
    "single_round": {"max_recall_rounds": 1},
}

MEMORY_VARIANTS: Dict[str, Dict[str, object]] = {
    "no_scene": {"use_scene_item": False},
}

PRIMARY_DESIGN: Tuple[str, ...] = ("full", "no_priming", "no_sdm", "neither")
ALL_VARIANTS: Tuple[str, ...] = tuple(RETRIEVAL_VARIANTS) + tuple(MEMORY_VARIANTS)


def variant_overrides(name: str) -> Dict[str, object]:
    if name in RETRIEVAL_VARIANTS:
        return dict(RETRIEVAL_VARIANTS[name])
    if name in MEMORY_VARIANTS:
        return dict(MEMORY_VARIANTS[name])
    raise ValueError(
        f"Unknown variant {name!r}; choose from {', '.join(ALL_VARIANTS)}."
    )


def is_memory_variant(name: str) -> bool:
    return name in MEMORY_VARIANTS


def apply_variant(config: EngramConfig, name: str) -> EngramConfig:
    """Return a copy of ``config`` with the variant's switches applied."""
    return replace(config, **variant_overrides(name))
