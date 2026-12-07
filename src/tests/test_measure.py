"""unit tests for src/measure.py on a synthetic toy space (numpy only, no real
embeddings, links or dictionaries; outputs go to pytest's tmp_path only).

Run: "$NLP_PYTHON" -m pytest src/tests/test_measure.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import measure as M  # noqa: E402

EN = ["knight", "horse", "lady", "sword", "castle", "road", "giant", "squire", "inn", "windmill",
      "armour", "lance", "village", "priest", "barber", "night", "field", "river", "mountain", "book"]
ES = ["caballero", "caballo", "dama", "espada", "castillo", "camino", "gigante", "escudero",
      "venta", "molino", "armadura", "lanza", "aldea", "cura", "barbero", "noche", "campo", "río",
      "montaña", "libro"]


def _space(name, keys, vecs, counts=None):
    return M.Space(name, list(keys), {k: i for i, k in enumerate(keys)},
                   np.asarray(vecs, np.float32), None if counts is None else np.asarray(counts))


def _toy(d=16, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((len(EN), d))
    R, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X = Y @ R.T + noise * rng.standard_normal(Y.shape)  # es = en R^T  ->  W = R
    counts = np.arange(len(EN), 0, -1) * 100
    return _space("es", ES, X, counts), _space("en", EN, Y, counts), R.astype(np.float32)


def _links(n_rep=5):
    return [(f"I_00{c}", r, es, en) for c in (1, 2) for r in range(n_rep)
            for es, en in zip(ES, EN)]


def test_positive_control_translator_equals_dict():
    src, tgt, W = _toy()
    top = M.dict_top([("caballero", "knight"), ("caballero", "gentleman")], tgt)
    pc = M.positive_control(src, tgt, W, top, _links())
    assert pc["dict_top"] == "knight" and pc["equal"] is True
    assert pc["cos_translator"] == pytest.approx(pc["cos_dict"]) and pc["cos_translator"] > 0.9


def test_dict_top_first_in_vocab_entry_file_order():
    _, tgt, _ = _toy()
    top = M.dict_top([("dama", "dame"), ("dama", "lady"), ("dama", "knight")], tgt)
    assert top == {"dama": "lady"}  # 'dame' not in vocab, 'lady' precedes 'knight'


def test_drift_is_dict_minus_translator_and_jaccard_bounds():
    src, tgt, W = _toy()
    muse = [(a, b) for a, b in zip(ES, EN)]
    links = _links(1) + [("I_003", 0, "caballero", "horse")]  # one deliberately "loose" link
    ls = M.link_stats(src, tgt, W, links, M.dict_top(muse, tgt), k=3, pool_n=20)
    v = ls.values
    assert ls.covered.all()
    np.testing.assert_allclose(v["drift"], v["cos_dict"] - v["cos_translator"], atol=1e-6)
    assert np.all((v["jaccard10"] >= 0) & (v["jaccard10"] <= 1))
    assert v["drift"][:-1] == pytest.approx(0, abs=1e-6)  # translator == dict word
    assert v["drift"][-1] > 0.3  # caballero->horse departs from the dict word


def test_jaccard_and_drop_word():
    A = np.array([[5, 1, 2, 3], [7, 8, 9, 10]])
    out = M.drop_word(A, np.array([5, -1]), 3)
    assert out.tolist() == [[1, 2, 3], [7, 8, 9]]
    assert M.jaccard_rows(np.array([[1, 2, 3]]), np.array([[1, 2, 3]]))[0] == 1.0
    assert M.jaccard_rows(np.array([[1, 2, 3]]), np.array([[3, 4, 5]]))[0] == pytest.approx(1 / 5)


def test_coverage_counts_oov():
    src, tgt, W = _toy()
    links = _links(1) + [("I_001", 0, "quijote", "knight"), ("I_001", 0, "dama", "dame")]
    ls = M.link_stats(src, tgt, W, links, {}, k=3, pool_n=20)
    assert ls.covered.sum() == 2 * len(ES) and not ls.covered[-2:].any()
    assert np.isnan(ls.values["cos_translator"][-2:]).all() and np.isnan(ls.values["drift"]).all()


def test_permutation_stays_within_bin():
    rng = np.random.default_rng(1)
    groups = np.array([0, 0, 0, 1, 1, 1, 1])
    vals = np.array([10, 11, 12, 20, 21, 22, 23])
    for _ in range(20):
        p = M.permute_within(groups, vals, rng)
        assert sorted(p[:3]) == [10, 11, 12] and sorted(p[3:]) == [20, 21, 22, 23]


def test_quantile_bins_five():
    b = M.quantile_bins(np.arange(100, dtype=float))
    assert sorted(set(b.tolist())) == [0, 1, 2, 3, 4] and np.bincount(b).min() >= 19


def test_measure_aligned_beats_null_and_random_does_not():
    src, tgt, W = _toy()
    muse = list(zip(ES, EN))
    res = M.measure(("full", src, tgt, W), [("boot00", src, tgt, W), ("boot01", src, tgt, W)],
                    _links(), {}, muse, k=3, pool_n=20, boot=200, perms=200, seed=3,
                    w_train={"caballero"}, log=lambda *a: None)
    s = res["summary"]
    assert s["bar"]["passed"] and s["bar"]["p"] < 0.01 and s["coverage"] == 1.0
    assert s["positive_control"]["equal"]
    ov = {r["stat"]: r for r in res["rows"] if r["scope"] == "overall"}
    assert ov["cos_translator"]["ci_lo"] <= ov["cos_translator"]["mean"] <= ov["cos_translator"]["ci_hi"]
    assert ov["drift"]["seed_sd"] == pytest.approx(0, abs=1e-9)  # identical replicates
    scopes = {r["scope"] for r in res["rows"]}
    assert {"overall", "overall_w_heldout", "es_freq_q1"} <= scopes
    assert [r["chapter"] for r in res["chapter_rows"]] == ["I_001", "I_002"]
    # scrambled links (each ES word paired with another word's EN): no better than null
    shift = [(c, r, es, EN[(EN.index(en) + 7) % len(EN)]) for c, r, es, en in _links()]
    bad = M.measure(("full", src, tgt, W), [], shift, {}, muse, k=3, pool_n=20, boot=50,
                    perms=200, seed=3, log=lambda *a: None)["summary"]
    assert not bad["bar"]["passed"] and bad["bar"]["p"] > 0.01


def test_write_outputs_and_sidecars(tmp_path):
    src, tgt, W = _toy()
    res = M.measure(("full", src, tgt, W), [], _links(1), {}, list(zip(ES, EN)), k=3, pool_n=20,
                    boot=20, perms=20, seed=0, log=lambda *a: None)
    a, b = M.write_outputs(res, tmp_path / "measure_static_toy.csv",
                           dict(space="toy", models=dict(full=["toy_es", "toy_en"]),
                                corpus=["toy"], links=dict(tag="toy links")))
    assert a.exists() and b.exists() and b.name == "measure_static_toy_chapters.csv"
    for p in (a, b):
        side = json.loads(p.with_suffix(".provenance.json").read_text())
        assert side["corpus"] == ["toy"] and side["links"]["tag"] == "toy links"
        assert side["models"]["full"] == ["toy_es", "toy_en"] and len(side["sha256_csv"]) == 64


def test_load_vec_space_lowercases_and_keeps_first(tmp_path):
    pytest.importorskip("gensim")
    p = tmp_path / "toy.vec"
    p.write_text("3 2\nKnight 1 0\nknight 0 1\nHorse 0.5 0.5\n", encoding="utf-8")
    sp = M.load_vec_space(p, "toy", limit=10)
    assert sp.index_to_key == ["knight", "horse"] and sp.vectors[0].tolist() == [1.0, 0.0]


def test_content_filter_applies_function_words():
    assert M.is_content_link("caballero", "knight")
    assert not M.is_content_link("más", "more")      # accented function word
    assert not M.is_content_link("el", "knight")     # ASCII stoplist
    assert not M.is_content_link("caballero", "the")


def test_sidecar_embeddings_records_and_top200k_defaults(tmp_path):
    import hashlib
    f = tmp_path / "es.vec"
    f.write_bytes(b"abc")
    side = json.loads(M.write_sidecar(_wcsv(tmp_path), [{"a": 1}], dict(
        models=dict(full=[str(f), "missing.vec"], replicates=[]))).read_text())
    e = side["embeddings"]
    assert e[0]["sha256"] == hashlib.sha256(b"abc").hexdigest() and e[0]["mtime"] == f.stat().st_mtime
    assert e[1]["sha256"] is None and e[1]["path"] == "missing.vec"
    src = Path(M.__file__).read_text()
    assert 'wiki.es.align.top200k.vec' in src and 'wiki.en.align.top200k.vec' in src


def _wcsv(tmp_path):
    p = tmp_path / "x.csv"
    p.write_text("a\n1\n")
    return p
