"""Semantic similarity versus binary-address overlap (Section 4.3).

Before measuring end-to-end performance, check that semantic neighbours share
informative locations often enough to support recall. Pairs are analysed
separately as scene variants (identical relation, different scene), related
pairs (shared source passage or shared entity) and unrelated random pairs.
"""

from collections import defaultdict
from itertools import combinations
from typing import Dict, List, Tuple

import numpy as np

from ..memory.memory_fabric import DualLayerMemoryFabric
from ..memory.sparse_distributed_memory import SparseDistributedMemory
from ..utils.text import normalize_text


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 3:
        return float("nan")
    rank_x = np.argsort(np.argsort(x)).astype(np.float64)
    rank_y = np.argsort(np.argsort(y)).astype(np.float64)
    if rank_x.std() == 0 or rank_y.std() == 0:
        return float("nan")
    return float(np.corrcoef(rank_x, rank_y)[0, 1])


def _pair_statistics(
    pairs: List[Tuple[int, int]], ids, vectors, sdm
) -> Dict[str, np.ndarray]:
    cosine, overlap, jaccard = [], [], []
    for left, right in pairs:
        cosine.append(float(vectors[left] @ vectors[right]))
        address_left, address_right = sdm.address_of(ids[left]), sdm.address_of(
            ids[right]
        )
        overlap.append(len(np.intersect1d(address_left, address_right)) / sdm.sparsity)
        locations_left, locations_right = set(
            sdm.locations_of(ids[left]).tolist()
        ), set(sdm.locations_of(ids[right]).tolist())
        union = locations_left | locations_right
        jaccard.append(
            len(locations_left & locations_right) / len(union) if union else 0.0
        )
    return {
        "cosine": np.asarray(cosine),
        "address_overlap": np.asarray(overlap),
        "location_jaccard": np.asarray(jaccard),
    }


def _describe(stats: Dict[str, np.ndarray]) -> Dict[str, float]:
    if stats["cosine"].size == 0:
        return {"pairs": 0}
    return {
        "pairs": int(stats["cosine"].size),
        "mean_cosine": float(stats["cosine"].mean()),
        "mean_address_overlap": float(stats["address_overlap"].mean()),
        "mean_location_jaccard": float(stats["location_jaccard"].mean()),
        "share_any_location": float((stats["location_jaccard"] > 0).mean()),
    }


def address_overlap_diagnostic(
    fabric: DualLayerMemoryFabric,
    sdm: SparseDistributedMemory,
    max_pairs: int = 2000,
    seed: int = 0,
) -> Dict[str, object]:
    ids = [engram_id for engram_id in fabric.engram_ids() if engram_id in sdm]
    if len(ids) < 2:
        return {
            "engrams": len(ids),
            "note": "at least two addressed engrams are required",
        }
    vectors = fabric.context.vectors(ids)
    rng = np.random.default_rng(seed)

    by_relation, by_entity, by_passage = (
        defaultdict(list),
        defaultdict(list),
        defaultdict(list),
    )
    for position, engram_id in enumerate(ids):
        engram = fabric.engram(engram_id)
        by_relation[
            (
                normalize_text(engram.subject),
                normalize_text(engram.relation),
                normalize_text(engram.target),
            )
        ].append(position)
        by_entity[normalize_text(engram.subject)].append(position)
        by_entity[normalize_text(engram.target)].append(position)
        for passage_id in fabric.passages_of(engram_id):
            by_passage[passage_id].append(position)

    def collect(groups) -> List[Tuple[int, int]]:
        pairs = set()
        for members in groups.values():
            for left, right in combinations(sorted(set(members)), 2):
                pairs.add((left, right))
        pairs = sorted(pairs)
        if len(pairs) > max_pairs:
            pairs = [
                pairs[i] for i in rng.choice(len(pairs), size=max_pairs, replace=False)
            ]
        return pairs

    scene_variant_pairs = collect(by_relation)
    related_pairs = sorted(set(collect(by_entity)) | set(collect(by_passage)))
    related_set = set(related_pairs) | set(scene_variant_pairs)
    random_pairs = []
    attempts = 0
    while (
        len(random_pairs) < min(max_pairs, len(ids) * (len(ids) - 1) // 2)
        and attempts < max_pairs * 20
    ):
        attempts += 1
        left, right = sorted(rng.choice(len(ids), size=2, replace=False).tolist())
        if (left, right) not in related_set:
            random_pairs.append((left, right))

    groups = {
        "scene_variant": scene_variant_pairs,
        "related": related_pairs,
        "unrelated": random_pairs,
    }
    stats = {
        name: _pair_statistics(pairs, ids, vectors, sdm)
        for name, pairs in groups.items()
    }
    every = {
        key: np.concatenate([group[key] for group in stats.values()])
        for key in ("cosine", "address_overlap", "location_jaccard")
    }
    return {
        "engrams": len(ids),
        "groups": {name: _describe(group) for name, group in stats.items()},
        "spearman_cosine_vs_address_overlap": _spearman(
            every["cosine"], every["address_overlap"]
        ),
        "spearman_cosine_vs_location_jaccard": _spearman(
            every["cosine"], every["location_jaccard"]
        ),
    }
