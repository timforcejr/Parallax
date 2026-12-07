"""unit tests: shuffled-link builder, dev-only guarantee, freeze gate, bootstrap helper.

Run: "$NLP_PYTHON" -m pytest src/tests/test_ctx_quixote_drift.py -q
(numpy/scipy only; no vectors, no HF models).
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import ctx_quixote_drift as D  # noqa: E402


def _toy_chapter():
    # 4 sentences x 3 EN tokens; bins: two frequency bins, all lowercase "other"
    rows = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3])
    lower = ["house", "dog", "run", "house", "cat", "walk", "tree", "dog", "sing", "fish", "bird", "sky"]
    bins = [(0, 0, "other") if i % 2 == 0 else (1, 0, "other") for i in range(12)]
    return rows, lower, bins


def test_shuffled_never_same_sentence_or_same_word():
    rows, lower, bins = _toy_chapter()
    rng = np.random.default_rng(0)
    li, ci, lv = D.build_shuffled(rows, lower, bins, rows, lower, bins, k=2, rng=rng)
    assert len(li) > 0
    for a, c in zip(li, ci):
        assert rows[a] != rows[c], "shuffled partner from the link's own sentence"
        assert lower[a] != lower[c], "shuffled partner is the same word form"


def test_shuffled_matches_bin_at_finest_level():
    rows, lower, bins = _toy_chapter()
    li, ci, lv = D.build_shuffled(rows, lower, bins, rows, lower, bins, k=2,
                                  rng=np.random.default_rng(1))
    for a, c, level in zip(li, ci, lv):
        if level == 0:
            assert bins[a] == bins[c]
    assert (lv == 0).all()  # 6 tokens per bin across 4 sentences: always enough at level 0


def test_shuffled_coarsens_when_bin_too_small():
    rows = np.array([0, 1, 2, 3])
    lower = ["a1", "b1", "c1", "d1"]
    link_bins = [(0, 1, "noun")]
    cand_bins = [(0, 1, "noun"), (0, 0, "adv"), (0, 0, "verb"), (2, 0, "other")]
    li, ci, lv = D.build_shuffled(np.array([0]), ["zz"], link_bins, rows, lower, cand_bins, k=2,
                                  rng=np.random.default_rng(0))
    # level 0/1 pools contain only the same-sentence candidate -> fall to level 2 (fq=0)
    assert set(lv.tolist()) == {2}
    assert set(ci.tolist()) == {1, 2}


def test_shuffled_deterministic_with_seed():
    rows, lower, bins = _toy_chapter()
    a = D.build_shuffled(rows, lower, bins, rows, lower, bins, 2, np.random.default_rng(7))
    b = D.build_shuffled(rows, lower, bins, rows, lower, bins, 2, np.random.default_rng(7))
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_load_chapter_refuses_test_split_in_dev_stage():
    split_of = {"I_001": "dev", "I_002": "test"}
    with pytest.raises(PermissionError):
        D.load_chapter("I_002", "dev", split_of)


def test_select_layer_only_reads_dev_chapters():
    idx = []
    for ch, split in (("I_001", "dev"), ("I_002", "test")):
        for pos in range(3):
            for t in range(2):
                idx.append(dict(chapter=ch, split=split, row=pos, es_key=pos * 10_000 + t,
                                en_key=pos * 10_000 + t, es_word=f"es{pos}{t}",
                                en_word=f"en{pos}{t}", eflomal=True, simalign=t == 0,
                                es_freq=10 + pos, en_freq=10 + t))
    flags = {(r["chapter"], s, r[f"{s}_key"]): (False, 1) for r in idx for s in ("es", "en")}
    seen = []
    rng = np.random.default_rng(0)

    def loader(ch, allowed):
        assert allowed == "dev"
        seen.append(ch)
        if ch != "I_001":
            raise AssertionError(f"select touched non-dev chapter {ch}")
        keys = np.array(sorted({r["es_key"] for r in idx if r["chapter"] == ch}))
        v = rng.normal(size=(len(keys), D.N_LAYERS, 4)).astype(np.float16)
        return keys, v, keys, v + np.float16(0.01)

    mu = np.zeros((D.N_LAYERS, 4), dtype=np.float32)
    curve, chosen, dev = D.select_layer(idx, flags, loader, mu, mu)
    assert seen == ["I_001"]
    assert len(curve) == D.N_LAYERS and 0 <= chosen < D.N_LAYERS
    assert all(r["split"] == "dev" for r in dev["dev_keep"])


def test_fallback_links_dropped():
    idx = [dict(chapter="I_001", split="dev", row=p, es_key=p * 10_000, en_key=p * 10_000,
                es_word="x", en_word=f"w{p}", eflomal=True, simalign=False, es_freq=1, en_freq=1)
           for p in range(3)]
    flags = {("I_001", s, p * 10_000): (p == 1 and s == "en", 1) for p in range(3) for s in ("es", "en")}
    keep, c_keys, li, ci, lv = D._chapter_arrays(idx, flags, np.array([0.5]), "dev")
    assert [r["row"] for r in keep] == [0, 2]
    assert 10_000 not in c_keys.tolist()  # fallback token also removed from the candidate pool


def test_require_freeze_aborts_without_select(tmp_path, monkeypatch):
    monkeypatch.setattr(D, "CURVE_CSV", tmp_path / "curve.csv")
    monkeypatch.setattr(D, "DEV_STATS", tmp_path / "dev_stats.npz")
    with pytest.raises(SystemExit):
        D.require_freeze()


def test_weighted_quantile_matches_numpy_on_resample():
    rng = np.random.default_rng(3)
    vals = np.sort(rng.normal(size=50))
    w = rng.integers(0, 3, 50)
    expanded = np.repeat(vals, w)
    assert D.weighted_quantile(vals, w, 0.5) == pytest.approx(
        np.percentile(expanded, 50, method="inverted_cdf"))


def test_auc_direction():
    al = np.array([0.1, 0.2, 0.3])
    sh = np.array([0.5, 0.6, 0.7])
    assert D.auc_greater(al, sh) == 1.0
    assert D.auc_greater(sh, al) == 0.0


def test_word_flag_rules():
    assert D.word_flag("señor", "sir", 3) == "honorific"
    assert D.word_flag("Dulcinea", "Dulcinea", 4) == "name"
    assert D.word_flag("Sancho", "Sancho", 0) == "name"
    assert D.word_flag("gigante", "gigante", 2) == "untranslated"
    assert D.word_flag("locura", "madness", 2) == ""
    assert D.word_flag("él", "himself", 2) == "function_word"
    assert D.word_flag("mesmo", "same", 2) == "archaic_form"
