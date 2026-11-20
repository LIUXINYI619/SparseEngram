"""Section 5.2: the illustrative recall calculation and Table 2, reproduced exactly."""

import pytest

from sparseengram.memory import (
    SparseDistributedMemory,
    hamming_distance,
    support_from_bits,
)

LOCATIONS = ["11100000", "11010000", "10011000"]  # a1, a2, a3
X1 = "11100000"  # e1: Zhang San was responsible for Project A in 2024
X2 = "10011000"  # e2: Zhang San was not responsible for Project A in 2025


@pytest.fixture
def memory():
    sdm = SparseDistributedMemory.from_bitstrings(LOCATIONS, radius=2)
    sdm.write("e1", support_from_bits(X1))
    sdm.write("e2", support_from_bits(X2))
    return sdm


def test_equation_8_distances():
    assert hamming_distance(support_from_bits(X1), support_from_bits(LOCATIONS[0])) == 0
    assert hamming_distance(support_from_bits(X1), support_from_bits(LOCATIONS[1])) == 2
    assert hamming_distance(support_from_bits(X1), support_from_bits(LOCATIONS[2])) == 4
    assert hamming_distance(support_from_bits(X2), support_from_bits(LOCATIONS[1])) == 2


def test_activation_sets(memory):
    # The paper numbers locations from one; the implementation numbers them from zero.
    assert memory.activate(support_from_bits(X1)).tolist() == [0, 1]
    assert memory.activate(support_from_bits(X2)).tolist() == [1, 2]


def test_table_2_counts_and_loads(memory):
    assert [memory.count(j, "e1") for j in range(3)] == [1, 1, 0]
    assert [memory.count(j, "e2") for j in range(3)] == [0, 1, 1]
    assert memory.loads.tolist() == [1, 2, 1]
    assert memory.stored_associations() == 4


def test_support_scores_for_the_2024_question(memory):
    union = memory.union_activation(["e1"])
    assert union == [0, 1]
    support = memory.support_scores(union)
    assert support["e1"] == pytest.approx(0.75)
    assert support["e2"] == pytest.approx(0.25)


def test_repeated_write_does_not_add_counts(memory):
    memory.write("e1", support_from_bits(X1))
    assert memory.loads.tolist() == [1, 2, 1]


def test_erase_restores_loads(memory):
    memory.erase("e2")
    assert memory.loads.tolist() == [1, 1, 0]
    assert memory.support_scores([0, 1]) == {"e1": pytest.approx(1.0)}
