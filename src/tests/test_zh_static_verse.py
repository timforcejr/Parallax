"""toy tests for src/zh_static_verse.py (no real models or CUV text)."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zh_static_verse as S  # noqa: E402


class KV:
    def __init__(self, d):
        self.d = {k: np.array(v, dtype=np.float32) for k, v in d.items()}
        self.key_to_index = {k: i for i, k in enumerate(d)}

    def __getitem__(self, k):
        return self.d[k]


def test_verse_vec_mean_norm_and_oov():
    kv = KV({"a": [1, 0], "b": [0, 1]})
    v = S.verse_vec("a b zzz", str.split, kv)
    assert np.allclose(v, [2 ** -.5, 2 ** -.5])
    assert S.verse_vec("zzz", str.split, kv) is None
    W = np.array([[0, 1], [1, 0]], dtype=np.float32)
    assert np.allclose(S.verse_vec("a", str.split, kv, W), [0, 1])


def test_scores_and_auc_rows():
    kv = KV({"a": [1, 0], "b": [0, 1]})
    f = lambda t: S.verse_vec(t, str.split, kv)
    anchors = [dict(key=f"G {i}:1", chap=f"G {i}", en="a", tgt="a", split="test") for i in range(6)]
    anchors[5]["tgt"] = "zzz"   # no vocab -> NaN, dropped
    negs = [{t: (None, "b") for t in S.X.NEG_TYPES} for _ in anchors]
    negs[0]["adjacent"] = (None, None)
    good, neg = S.static_scores(anchors, negs, f, f)
    assert np.isnan(good[5]) and np.isnan(neg["adjacent"][0]) and good[0] == 1.0 and neg["garbled"][1] == 0.0
    rows = S.rows_from_scores(anchors, good, neg, "test", B=20)
    by = {r["neg_type"]: r for r in rows}
    assert by["garbled"]["auc"] == 1.0 and by["garbled"]["n"] == 5 and by["adjacent"]["n"] == 4
