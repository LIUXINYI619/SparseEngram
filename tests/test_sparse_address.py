import numpy as np
import pytest

from sparseengram.memory import (
    SparseAddressMapper,
    SparseDistributedMemory,
    activation_probability,
    calibrate_radius,
    expected_activations,
    expected_random_distance,
    expected_random_overlap,
)


def test_addresses_have_constant_weight_and_are_deterministic(tmp_path):
    vectors = np.random.default_rng(0).standard_normal((5, 64)).astype(np.float32)
    first = SparseAddressMapper(
        256, 16, seed=3, path=str(tmp_path / "projection.npy")
    ).map(vectors)
    second = SparseAddressMapper(
        256, 16, seed=3, path=str(tmp_path / "projection.npy")
    ).map(vectors)
    assert first.shape == (5, 16)
    assert all(len(set(row.tolist())) == 16 for row in first)
    assert np.array_equal(first, second)
    assert all(np.all(np.diff(row) > 0) for row in first)


def test_ties_resolve_to_lower_indices():
    support = SparseAddressMapper(64, 8, seed=0).map(
        np.zeros((1, 16), dtype=np.float32)
    )[0]
    assert support.tolist() == list(range(8))


def test_encoder_dimension_change_is_rejected():
    mapper = SparseAddressMapper(64, 8, seed=0)
    mapper.map(np.ones((1, 16), dtype=np.float32))
    with pytest.raises(ValueError, match="rebuilt"):
        mapper.map(np.ones((1, 32), dtype=np.float32))


def test_similar_vectors_share_more_coordinates_than_random_ones():
    rng = np.random.default_rng(1)
    base = rng.standard_normal(128)
    near = base + 0.1 * rng.standard_normal(128)
    far = rng.standard_normal(128)
    mapper = SparseAddressMapper(512, 32, seed=5)
    a, b, c = mapper.map(np.stack([base, near, far]))
    assert len(np.intersect1d(a, b)) > len(np.intersect1d(a, c))


def test_analytical_relations():
    assert expected_random_overlap(1024, 32) == pytest.approx(1.0)
    assert expected_random_distance(1024, 32) == pytest.approx(62.0)
    assert activation_probability(1024, 32, 64) == pytest.approx(1.0)
    radius = calibrate_radius(1024, 32, 4096, 48)
    assert expected_activations(1024, 32, 4096, radius) >= 48
    assert expected_activations(1024, 32, 4096, radius - 2) < 48


def test_empirical_activation_matches_m_p_rho():
    dim, sparsity, locations = 256, 16, 2000
    radius = calibrate_radius(dim, sparsity, locations, 20)
    sdm = SparseDistributedMemory(dim, sparsity, locations, radius, seed=11)
    rng = np.random.default_rng(2)
    counts = [
        sdm.activate(np.sort(rng.choice(dim, sparsity, replace=False))).size
        for _ in range(200)
    ]
    expected = expected_activations(dim, sparsity, locations, radius)
    assert np.mean(counts) == pytest.approx(expected, rel=0.25)


def test_sdm_persistence_roundtrip(tmp_path):
    sdm = SparseDistributedMemory(
        128, 8, 300, radius=10, seed=4, directory=str(tmp_path)
    )
    rng = np.random.default_rng(0)
    for index in range(20):
        sdm.write(f"e{index}", np.sort(rng.choice(128, 8, replace=False)))
    sdm.save()
    reloaded = SparseDistributedMemory(
        128, 8, 300, radius=10, seed=4, directory=str(tmp_path)
    )
    assert reloaded.loads.tolist() == sdm.loads.tolist()
    assert reloaded.coverage_failures == sdm.coverage_failures
    union = sdm.union_activation(["e0", "e1"])
    assert reloaded.support_scores(union) == pytest.approx(sdm.support_scores(union))


def test_empty_activation_is_recorded_as_coverage_failure():
    sdm = SparseDistributedMemory.from_bitstrings(["11000000", "00110000"], radius=0)
    assert sdm.write("orphan", np.asarray([4, 5])).size == 0
    assert "orphan" in sdm.coverage_failures
    assert sdm.stored_associations() == 0
