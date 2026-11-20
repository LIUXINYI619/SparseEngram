"""Reproduces the analytical and illustrative results of Section 5 offline.

* Table 2: exact counts of the eight-bit example;
* Equation 7: support scores 0.75 and 0.25 for the 2024 question;
* Section 3.5: priming scores 0.80 / 0.45 for semantic scores 0.60 / 0.65;
* Section 5.1: expected overlap, distance and activated-location count.
"""

import numpy as np
import _shared  # noqa: F401  (adds src/ to the import path)

from sparseengram.data_types import ContextualCues, SceneItem
from sparseengram.memory import (
    SparseDistributedMemory,
    calibrate_radius,
    expected_activations,
    expected_random_distance,
    expected_random_overlap,
    hamming_distance,
    support_from_bits,
)
from sparseengram.retrieval import ContextualCuePriming

LOCATIONS = ["11100000", "11010000", "10011000"]
ENGRAMS = {
    "e1 (2024, responsible)": "11100000",
    "e2 (2025, not responsible)": "10011000",
}


def table_2() -> None:
    sdm = SparseDistributedMemory.from_bitstrings(LOCATIONS, radius=2)
    for name, bits in ENGRAMS.items():
        activated = sdm.activate(support_from_bits(bits))
        sdm.write(name, support_from_bits(bits))
        print(f"A(x) for {name}: {{{', '.join(str(j + 1) for j in activated)}}}")
    print("\nTable 2")
    print(f"{'Location':>8} {'Address':>10} {'C_j1':>5} {'C_j2':>5} {'L_j':>4}")
    names = list(ENGRAMS)
    for j, bits in enumerate(LOCATIONS):
        print(
            f"{j + 1:>8} {bits:>10} {sdm.count(j, names[0]):>5} {sdm.count(j, names[1]):>5} {int(sdm.loads[j]):>4}"
        )
    union = sdm.union_activation([names[0]])
    support = sdm.support_scores(union)
    print(f"\nU(q) = {{{', '.join(str(j + 1) for j in union)}}}")
    for name in names:
        print(f"support({name}) = {support.get(name, 0.0):.2f}")
    print(
        "d_H(x1, a3) =",
        hamming_distance(
            support_from_bits(ENGRAMS[names[0]]), support_from_bits(LOCATIONS[2])
        ),
    )


def priming_example() -> None:
    priming = ContextualCuePriming(weight=0.2)
    scores = priming.prime(
        np.array([0.60, 0.65, 0.60]),
        [SceneItem(time="2024"), SceneItem(time="2025"), SceneItem()],
        ContextualCues(conditions={"time": "2024"}),
    )
    print("\nPriming (lambda = 0.2, cue time = 2024)")
    for label, value in zip(
        ["matching scene 0.60", "conflicting scene 0.65", "unspecified scene 0.60"],
        scores,
    ):
        print(f"  {label:>24} -> {value:.2f}")


def analytical_relations(
    dim: int = 1024, sparsity: int = 32, locations: int = 4096
) -> None:
    print(f"\nAnalytical relations for D={dim}, s={sparsity}, M={locations}")
    print(f"  expected overlap s^2/D = {expected_random_overlap(dim, sparsity):.3f}")
    print(
        f"  expected distance 2s(1 - s/D) = {expected_random_distance(dim, sparsity):.3f}"
    )
    for radius in range(48, 62, 2):
        print(
            f"  rho={radius:>2}: M p_rho = {expected_activations(dim, sparsity, locations, radius):10.3f}"
        )
    print(
        f"  radius calibrated for 48 expected activations: {calibrate_radius(dim, sparsity, locations, 48)}"
    )


if __name__ == "__main__":
    table_2()
    priming_example()
    analytical_relations()
