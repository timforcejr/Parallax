import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import viz_rsa as r


def test_rsa_label_permutation_and_identical_geometry():
    v = np.random.default_rng(3).normal(size=(12, 5))
    a = r.cosine(v)
    rho, p, null = r.rsa(a, a, permutations=499)
    assert np.isclose(rho, 1) and p <= .01
    assert len(null) == 499 and np.all(np.abs(null) <= 1 + 1e-12)
    assert np.allclose(null, r.rsa(a, a, permutations=499)[2])


def test_mds_recovers_chord_distances_for_planar_points():
    theta = np.arange(12) * 2 * np.pi / 12
    v = np.column_stack([np.cos(theta), np.sin(theta)])
    a = r.cosine(v)
    m = r.classical_mds(a)
    distances = ((m[:, None] - m[None, :]) ** 2).sum(axis=2)
    assert np.allclose(distances, 2 - 2 * a, atol=1e-10)


def test_partial_controls_length_and_reject_zero_vectors():
    import pytest
    v = np.random.default_rng(5).normal(size=(12, 4))
    a = r.cosine(v)
    assert np.isclose(r.partial_rho(a, a, np.arange(1, 13), np.arange(2, 14)), 1)
    with pytest.raises(ValueError): r.cosine(np.zeros((3, 2)))


def test_rank_scale_and_p_floor():
    a = r.cosine(np.random.default_rng(1).normal(size=(10, 4)))
    m = r.rank_matrix(a)
    assert np.isnan(np.diag(m)).all() and np.nanmin(m) == 0 and np.nanmax(m) == 1 and np.allclose(m[np.isfinite(m)], m.T[np.isfinite(m)])
    assert r.p_report(1 / 10000) == '<=1e-4' and r.p_report(0.0123) == '0.0123'
    assert r.length_sim_rho(a, np.arange(1, 11)) <= 1
