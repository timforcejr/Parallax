import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from viz_arrows import fit, distances, sample, check_split
import pytest


def test_dev_centering_and_projection_distances():
    a = np.array([[0., 0., 0.], [2., 0., 0.], [0., 1., 0.], [2., 1., 0.]])
    b = a + [5., -3., 0.]
    means, pca = fit(a, b)
    pa, pb, full, projected = distances(a, b, means, pca)
    np.testing.assert_allclose(full, 0, atol=1e-12)
    np.testing.assert_allclose(projected, 0, atol=1e-12)
    assert pa.shape == pb.shape == (4, 2)


def test_sampling_is_fixed_and_without_replacement():
    a = sample(200)
    assert len(a) == len(set(a)) == 100
    np.testing.assert_array_equal(a, sample(200))


def _a(k, c, s): return dict(key=k, chap=c, split=s)


def test_split_checks():
    assert check_split('hi', [_a('1:1', 'c1', 'dev'), _a('1:2', 'c1', 'test')]) == 'verse-level split'
    with pytest.raises(ValueError): check_split('hi', [_a('1:1', 'c1', 'dev'), _a('1:1', 'c1', 'test')])
    with pytest.raises(ValueError): check_split('zh', [_a('1:1', 'c1', 'dev'), _a('1:2', 'c1', 'test')])
    assert check_split('zh', [_a('1:1', 'c1', 'dev'), _a('2:1', 'c2', 'test')]) == 'chapter-level split'
