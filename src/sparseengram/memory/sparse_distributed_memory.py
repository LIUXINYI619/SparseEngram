"""Sparse distributed memory used as a retrieval index over engram identifiers.

Storage locations a_1..a_M are fixed constant-weight addresses. An address x
activates A(x) = {j : d_H(x, a_j) <= rho} (Equation 3). Writing engram i
increments C_ji for every activated location (Equation 4). Each engram is
written once, so individual entries stay zero or one; cumulative location load
L_j arises from different engrams sharing a location.

The index never reconstructs facts from the aggregate response: it returns
identifiers whose authoritative records live in the conceptual context layer.
"""

import os
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence

import numpy as np

from ..utils.json_utils import (
    atomic_save_npy,
    atomic_save_npz,
    atomic_write_json,
    read_json,
)
from .sparse_address import support_from_bits


def sample_location_supports(
    num_locations: int, dim: int, sparsity: int, seed: int
) -> np.ndarray:
    """Draw M constant-weight addresses uniformly at random."""
    rng = np.random.default_rng(seed + 1_000_003)
    supports = np.empty((num_locations, sparsity), dtype=np.int32)
    for row in range(num_locations):
        supports[row] = np.sort(rng.choice(dim, size=sparsity, replace=False))
    return supports


class SparseDistributedMemory:
    STATE_FILE = "sdm_state.json"
    ARRAYS_FILE = "sdm_associations.npz"
    LOCATIONS_FILE = "sdm_locations.npy"

    def __init__(
        self,
        dim: int,
        sparsity: int,
        num_locations: int,
        radius: int,
        seed: int = 0,
        directory: Optional[str] = None,
        location_supports: Optional[np.ndarray] = None,
    ) -> None:
        self.dim = dim
        self.sparsity = sparsity
        self.radius = radius
        self.seed = seed
        self.directory = directory

        locations_path = (
            os.path.join(directory, self.LOCATIONS_FILE) if directory else None
        )
        if location_supports is not None:
            supports = np.asarray(location_supports, dtype=np.int32)
        elif locations_path and os.path.exists(locations_path):
            supports = np.load(locations_path, allow_pickle=False).astype(np.int32)
        else:
            supports = sample_location_supports(num_locations, dim, sparsity, seed)
        if supports.ndim != 2 or supports.shape[1] != sparsity:
            raise ValueError(
                "Location addresses must form an (M, s) array of supports."
            )
        self.location_supports = supports
        self.num_locations = int(supports.shape[0])
        self._location_bits = np.zeros((self.num_locations, dim), dtype=bool)
        self._location_bits[np.arange(self.num_locations)[:, None], supports] = True

        self.loads = np.zeros(self.num_locations, dtype=np.int64)
        self._counts: Dict[int, Dict[str, int]] = defaultdict(dict)
        self._addresses: Dict[str, np.ndarray] = {}
        self._locations_of: Dict[str, np.ndarray] = {}
        self.coverage_failures: set = set()
        if directory:
            self._load_state()

    # ------------------------------------------------------------------ construction helpers
    @classmethod
    def from_bitstrings(
        cls, location_bits: Sequence[str], radius: int
    ) -> "SparseDistributedMemory":
        """Build a memory with explicitly given location addresses (used by the illustrative example)."""
        supports = [support_from_bits(bits) for bits in location_bits]
        dims = {len(bits) for bits in location_bits}
        weights = {len(support) for support in supports}
        if len(dims) != 1 or len(weights) != 1:
            raise ValueError("Location addresses must share one length and one weight.")
        return cls(
            dim=dims.pop(),
            sparsity=weights.pop(),
            num_locations=len(supports),
            radius=radius,
            location_supports=np.stack(supports),
        )

    def identity(self) -> Dict[str, int]:
        return {
            "dim": self.dim,
            "sparsity": self.sparsity,
            "num_locations": self.num_locations,
            "radius": self.radius,
            "seed": self.seed,
        }

    # ------------------------------------------------------------------ activation and writing
    def distances(self, support: Sequence[int]) -> np.ndarray:
        """Hamming distances from one address to every location (Equation 8)."""
        overlap = self._location_bits[:, np.asarray(support, dtype=np.int64)].sum(
            axis=1, dtype=np.int64
        )
        return 2 * (self.sparsity - overlap)

    def activate(self, support: Sequence[int]) -> np.ndarray:
        """A(x): indices of locations within the activation radius (Equation 3)."""
        return np.flatnonzero(self.distances(support) <= self.radius).astype(np.int64)

    def write(self, engram_id: str, support: Sequence[int]) -> np.ndarray:
        """Write an engram once; repeated writes of the same identifier change nothing."""
        if engram_id in self._addresses:
            return self._locations_of[engram_id]
        support = np.asarray(support, dtype=np.int32)
        activated = self.activate(support)
        self._addresses[engram_id] = support
        self._locations_of[engram_id] = activated
        if activated.size == 0:
            self.coverage_failures.add(engram_id)
        for location in activated.tolist():
            self._counts[location][engram_id] = (
                self._counts[location].get(engram_id, 0) + 1
            )
            self.loads[location] += 1
        return activated

    def erase(self, engram_id: str) -> None:
        """Remove an engram's distributed entries (used when no supporting source remains)."""
        locations = self._locations_of.pop(engram_id, None)
        self._addresses.pop(engram_id, None)
        self.coverage_failures.discard(engram_id)
        if locations is None:
            return
        for location in locations.tolist():
            count = self._counts[location].pop(engram_id, 0)
            self.loads[location] -= count
            if not self._counts[location]:
                del self._counts[location]

    def clear(self) -> None:
        self.loads[:] = 0
        self._counts.clear()
        self._addresses.clear()
        self._locations_of.clear()
        self.coverage_failures.clear()

    # ------------------------------------------------------------------ recall
    def __contains__(self, engram_id: str) -> bool:
        return engram_id in self._addresses

    def address_of(self, engram_id: str) -> np.ndarray:
        return self._addresses[engram_id]

    def locations_of(self, engram_id: str) -> np.ndarray:
        return self._locations_of.get(engram_id, np.zeros(0, dtype=np.int64))

    def count(self, location: int, engram_id: str) -> int:
        """C_ji."""
        return self._counts.get(location, {}).get(engram_id, 0)

    def union_activation(self, engram_ids: Iterable[str]) -> List[int]:
        """U(q): union of A(x_i) over accepted clues, each clue keeping its own address (Equation 6)."""
        union = set()
        for engram_id in engram_ids:
            union.update(self.locations_of(engram_id).tolist())
        return sorted(union)

    def support_scores(self, locations: Sequence[int]) -> Dict[str, float]:
        """support_i = (1/|U|) sum_{j in U} C_ji / max(1, L_j) for every identifier in U (Equation 7)."""
        locations = sorted(set(int(location) for location in locations))
        if not locations:
            return {}
        totals: Dict[str, float] = defaultdict(float)
        for location in locations:
            normaliser = max(1, int(self.loads[location]))
            for engram_id, count in self._counts.get(location, {}).items():
                totals[engram_id] += count / normaliser
        size = len(locations)
        return {engram_id: total / size for engram_id, total in totals.items()}

    # ------------------------------------------------------------------ statistics
    def engram_ids(self) -> List[str]:
        return list(self._addresses)

    def stored_associations(self) -> int:
        return int(self.loads.sum())

    def activation_counts(self) -> np.ndarray:
        return np.asarray(
            [len(locations) for locations in self._locations_of.values()],
            dtype=np.int64,
        )

    def load_distribution(self) -> Dict[str, float]:
        loads = self.loads
        used = loads[loads > 0]
        percentiles = np.percentile(loads, [50, 90, 99]) if loads.size else [0, 0, 0]
        return {
            "locations": int(loads.size),
            "used_locations": int(used.size),
            "mean_load": float(loads.mean()) if loads.size else 0.0,
            "max_load": int(loads.max()) if loads.size else 0,
            "p50_load": float(percentiles[0]),
            "p90_load": float(percentiles[1]),
            "p99_load": float(percentiles[2]),
        }

    # ------------------------------------------------------------------ persistence
    def _load_state(self) -> None:
        state = read_json(os.path.join(self.directory, self.STATE_FILE), default=None)
        if state is None:
            return
        stored = state.get("config", {})
        expected = self.identity()
        if stored and stored != expected:
            raise ValueError(
                f"Stored SDM configuration {stored} differs from requested {expected}."
            )
        engram_ids = state.get("engram_ids", [])
        arrays_path = os.path.join(self.directory, self.ARRAYS_FILE)
        if engram_ids:
            arrays = np.load(arrays_path, allow_pickle=False)
            addresses = arrays["addresses"]
            for engram_id, address in zip(engram_ids, addresses):
                self._addresses[engram_id] = address.astype(np.int32)
                self._locations_of[engram_id] = np.zeros(0, dtype=np.int64)
            grouped: Dict[str, List[int]] = defaultdict(list)
            for location, engram_index, count in zip(
                arrays["assoc_location"].tolist(),
                arrays["assoc_engram"].tolist(),
                arrays["assoc_count"].tolist(),
            ):
                engram_id = engram_ids[engram_index]
                self._counts[location][engram_id] = count
                self.loads[location] += count
                grouped[engram_id].append(location)
            for engram_id, locations in grouped.items():
                self._locations_of[engram_id] = np.asarray(
                    sorted(locations), dtype=np.int64
                )
        self.coverage_failures = set(state.get("coverage_failures", []))

    def save(self) -> None:
        if not self.directory:
            return
        os.makedirs(self.directory, exist_ok=True)
        engram_ids = list(self._addresses)
        engram_index = {
            engram_id: position for position, engram_id in enumerate(engram_ids)
        }
        rows = [
            (location, engram_index[engram_id], count)
            for location, entries in self._counts.items()
            for engram_id, count in entries.items()
        ]
        rows.sort()
        addresses = (
            np.stack([self._addresses[engram_id] for engram_id in engram_ids])
            if engram_ids
            else np.zeros((0, self.sparsity), dtype=np.int32)
        )
        atomic_save_npy(
            os.path.join(self.directory, self.LOCATIONS_FILE), self.location_supports
        )
        atomic_save_npz(
            os.path.join(self.directory, self.ARRAYS_FILE),
            addresses=addresses.astype(np.int32),
            assoc_location=np.asarray([row[0] for row in rows], dtype=np.int64),
            assoc_engram=np.asarray([row[1] for row in rows], dtype=np.int64),
            assoc_count=np.asarray([row[2] for row in rows], dtype=np.int64),
        )
        atomic_write_json(
            os.path.join(self.directory, self.STATE_FILE),
            {
                "config": self.identity(),
                "engram_ids": engram_ids,
                "coverage_failures": sorted(self.coverage_failures),
            },
        )
