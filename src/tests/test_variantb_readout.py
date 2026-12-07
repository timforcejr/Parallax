import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import variantb_readout as V  # noqa: E402


def test_freq_band():
    assert V.freq_band(10) == "<500" and V.freq_band(500) == "500-2k" and V.freq_band(99999) == ">20k"


def test_movement_sorted_and_banded():
    r = pd.DataFrame(dict(es=["a", "b"], en=["x", "y"], rank_s1=[10, 3000], rank_s2=[10, 3000], rank_s3=[10, 3000],
                          residual_s1=[.5, .9], residual_s2=[.5, .9], residual_s3=[.5, .9],
                          residual_mean=[.5, .9], residual_sd=[0., 0.], sel_mutualnn=[True, False], sel_movement=[True, False]))
    m = V.movement_table(r)
    assert list(m.es) == ["b", "a"] and list(m.freq_band) == ["2k-5k", "<500"] and list(m.movement_rank) == [1, 2]


def test_per_word_mean_skips_nan():
    d = V.per_word_mean(["a", "a", "b", "c"], [1.0, 3.0, np.nan, 2.0])
    assert d == {"a": 2.0, "c": 2.0}


def test_spearman_monotone():
    m = pd.DataFrame(dict(es=list("abcd"), residual_mean=[1., 2., 3., 4.]))
    r = V.spearman_join(m, dict(a=.1, b=.2, c=.3, d=.4, z=9.))
    assert r["n_words"] == 4 and abs(r["spearman"] - 1) < 1e-9
