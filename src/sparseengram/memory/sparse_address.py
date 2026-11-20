"""Sparse addresses x = phi(z) in a constant-weight binary space (Equation 2).

The mapping applies a fixed random projection and sets the ``s`` largest
coordinates to one; ties are resolved toward the lower coordinate index. An
address is represented by its support, the sorted array of active coordinates.

The module also provides the analytical relations of Section 5.1: Hamming
distance between constant-weight addresses (Equation 8), expected overlap and
distance under independent uniform sampling, and the activation probability
p_rho used to choose the radius.
"""

import math
import os
from typing import Dict, Optional, Sequence

import numpy as np

from ..utils.json_utils import atomic_save_npy


class SparseAddressMapper:
    def __init__(
        self, dim: int, sparsity: int, seed: int, path: Optional[str] = None
    ) -> None:
        if not 0 < sparsity < dim:
            raise ValueError("Address sparsity must satisfy 0 < s < D.")
        self.dim = dim
        self.sparsity = sparsity
        self.seed = seed
        self.path = path
        self.projection: Optional[np.ndarray] = None
        if path and os.path.exists(path):
            projection = np.load(path, allow_pickle=False)
            if projection.shape[0] != dim:
                raise ValueError(
                    f"Stored projection has {projection.shape[0]} rows, expected D={dim}."
                )
            self.projection = projection.astype(np.float32)

    @property
    def input_dim(self) -> Optional[int]:
        return None if self.projection is None else int(self.projection.shape[1])

    def identity(self) -> Dict[str, int]:
        return {
            "dim": self.dim,
            "sparsity": self.sparsity,
            "seed": self.seed,
            "input_dim": self.input_dim,
        }

    def _ensure_projection(self, input_dim: int) -> None:
        if self.projection is None:
            rng = np.random.default_rng(self.seed)
            self.projection = (
                rng.standard_normal((self.dim, input_dim)) / math.sqrt(input_dim)
            ).astype(np.float32)
            if self.path:
                atomic_save_npy(self.path, self.projection)
        elif self.projection.shape[1] != input_dim:
            raise ValueError(
                f"Encoder dimension changed from {self.projection.shape[1]} to {input_dim}; "
                "the address index must be rebuilt."
            )

    def map(self, vectors: np.ndarray) -> np.ndarray:
        """Return an (n, s) int32 array with the sorted support of every address."""
        vectors = np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        if vectors.shape[0] == 0:
            return np.zeros((0, self.sparsity), dtype=np.int32)
        self._ensure_projection(vectors.shape[1])
        projected = vectors @ self.projection.T
        # A stable sort on the negated scores keeps the lower index first among ties.
        winners = np.argsort(-projected, axis=1, kind="stable")[:, : self.sparsity]
        return np.sort(winners, axis=1).astype(np.int32)


def support_from_bits(bits: str) -> np.ndarray:
    """Support of an address written as a bit string such as ``"11100000"``."""
    if set(bits) - {"0", "1"}:
        raise ValueError(f"Not a bit string: {bits!r}")
    return np.asarray(
        [position for position, bit in enumerate(bits) if bit == "1"], dtype=np.int32
    )


def bits_from_support(support: Sequence[int], dim: int) -> str:
    active = set(int(position) for position in support)
    return "".join("1" if position in active else "0" for position in range(dim))


def hamming_distance(support_x: Sequence[int], support_a: Sequence[int]) -> int:
    """d_H(x, a) = 2 (s - |supp(x) intersect supp(a)|) for addresses of equal weight s (Equation 8)."""
    if len(support_x) != len(support_a):
        raise ValueError(
            "Equation 8 applies to addresses with the same number of active coordinates."
        )
    overlap = len(set(map(int, support_x)) & set(map(int, support_a)))
    return 2 * (len(support_x) - overlap)


def expected_random_overlap(dim: int, sparsity: int) -> float:
    """Expected overlap s^2 / D of two independent uniformly sampled addresses."""
    return sparsity * sparsity / dim


def expected_random_distance(dim: int, sparsity: int) -> float:
    """Expected Hamming distance 2 s (1 - s / D)."""
    return 2 * sparsity * (1 - sparsity / dim)


def overlap_probability(dim: int, sparsity: int, overlap: int) -> float:
    """Hypergeometric probability that two random addresses share exactly ``overlap`` coordinates."""
    if overlap < 0 or overlap > sparsity or sparsity - overlap > dim - sparsity:
        return 0.0
    return (
        math.comb(sparsity, overlap)
        * math.comb(dim - sparsity, sparsity - overlap)
        / math.comb(dim, sparsity)
    )


def activation_probability(dim: int, sparsity: int, radius: int) -> float:
    """p_rho: probability that a uniformly drawn location lies within Hamming radius ``radius``."""
    minimum_overlap = max(0, math.ceil(sparsity - radius / 2))
    return sum(
        overlap_probability(dim, sparsity, overlap)
        for overlap in range(minimum_overlap, sparsity + 1)
    )


def expected_activations(
    dim: int, sparsity: int, num_locations: int, radius: int
) -> float:
    """Expected activated-location count M p_rho."""
    return num_locations * activation_probability(dim, sparsity, radius)


def calibrate_radius(
    dim: int, sparsity: int, num_locations: int, target_activations: float
) -> int:
    """Smallest even radius whose expected activation count reaches the target."""
    for radius in range(0, 2 * sparsity + 1, 2):
        if (
            expected_activations(dim, sparsity, num_locations, radius)
            >= target_activations
        ):
            return radius
    return 2 * sparsity
