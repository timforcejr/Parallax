"""Unit tests for the results-level cross-arm helpers in src/gpu_arm_robustness.py."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import gpu_arm_robustness as rob  # noqa: E402


def test_rho_boot_ci_brackets_rho_and_hits_one_for_monotone_data():
    rng = np.random.default_rng(0)
    a = rng.normal(size=500)
    rho, lo, hi = rob.rho_boot_ci(a, np.exp(a), n_boot=200)
    assert rho == pytest.approx(1.0) and lo == pytest.approx(1.0)
    b = a + rng.normal(scale=1.0, size=500)
    rho, lo, hi = rob.rho_boot_ci(a, b, n_boot=300)
    assert lo < rho < hi and 0.5 < rho < 0.9


def test_extreme_overlap_top_bottom_and_chance():
    words = [f"w{i}" for i in range(100)]
    a = np.arange(100.0)
    ov = rob.extreme_overlap(words, a, a, k=10)
    assert ov == dict(top=1.0, bottom=1.0, chance=0.1)
    ov = rob.extreme_overlap(words, a, -a, k=10)  # reversed ranking
    assert ov["top"] == 0.0 and ov["bottom"] == 0.0


def test_paired_diff_ci_sign_and_share():
    x = np.full(200, 0.5) + np.linspace(0, 0.01, 200)
    y = np.full(200, 0.3)
    m, lo, hi, share = rob.paired_diff_ci(x, y, n_boot=200)
    assert lo > 0 and lo <= m <= hi and share == 1.0
