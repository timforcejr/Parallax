import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import langdiff as L  # noqa: E402


def _synth(shift, n=600, d=20, seed=0):
    rng = np.random.default_rng(seed)
    Xen = L.unit(rng.normal(size=(n, d)))
    Xl = L.unit(rng.normal(size=(n, d)) + shift)
    P = np.stack([np.arange(100), np.arange(100)], 1)
    return Xen, Xl, P


def test_row_has_ci_and_separates():
    r0 = L.compute_row('x', *_synth(0.0), seed=1, n_boot=50)
    r1 = L.compute_row('x', *_synth(2.0), seed=1, n_boot=50)
    for k in ('centroid_gap', 'probe_bal_acc', 'pair_dist', 'within_dist', 'pair_ratio'):
        assert r1[k + '_lo'] <= r1[k] <= r1[k + '_hi'], k
    assert r1['centroid_gap'] > r0['centroid_gap']
    assert r1['probe_bal_acc'] > 0.9 > r0['probe_bal_acc'] - 0.2 and r0['probe_bal_acc'] < 0.65


def test_seeded_reproducible():
    a = L.compute_row('x', *_synth(1.0), seed=3, n_boot=30)
    b = L.compute_row('x', *_synth(1.0), seed=3, n_boot=30)
    assert a == b


def test_verify_inputs_fail_closed(tmp_path):
    f = tmp_path / 'a.bin'
    f.write_bytes(b'abc')
    good = L.sha256(f)
    assert L.verify_inputs({'a.bin': good}, tmp_path) == {'a.bin': good}
    with pytest.raises(SystemExit):
        L.verify_inputs({'a.bin': '0' * 64}, tmp_path)
    with pytest.raises(SystemExit):
        L.verify_inputs({'nope.bin': good}, tmp_path)


def test_cli_corrupted_input_exits_nonzero(tmp_path):
    (tmp_path / 'models').mkdir()
    r = subprocess.run([sys.executable, str(ROOT / 'src/langdiff.py'), '--root', str(tmp_path), '--out', str(tmp_path / 'o.csv'),
                        '--run-dir', str(tmp_path / 'run')], capture_output=True, text=True)
    assert r.returncode != 0 and not (tmp_path / 'o.csv').exists()
