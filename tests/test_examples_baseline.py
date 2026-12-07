"""tests: baseline rule (10x9 off-diagonal), stats, fractions. No model."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import examples_baseline as eb  # noqa: E402


def test_offdiag_count_and_stats():
    E = np.eye(10)
    T = np.eye(10)
    st, v = eb.baseline_stats(E, T)
    assert st["n"] == 90 and st["max"] == 0.0 and st["mean"] == 0.0 and len(v) == 90


def test_matching_pairs_excluded():
    E = np.eye(4)
    T = np.eye(4) * 0.9 + 0.1 * (1 - np.eye(4))
    st, _ = eb.baseline_stats(E, T)
    assert abs(st["mean"] - 0.1) < 1e-12


def test_frac_above_strict():
    assert eb.frac_above([0.5, 0.6, 0.7, 0.8], 0.7) == 0.25
