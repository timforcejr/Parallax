"""unit tests for src/measure_affect.py on a synthetic toy space (numpy only; no real
embeddings, links or lexicon; any file output goes to pytest's tmp_path only). HOME/XDG/
TMPDIR are redirected per test (test-isolation); the module under test reads no config.

Run: "$NLP_PYTHON" -m pytest src/tests/test_measure_affect.py -q
"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import measure as M  # noqa: E402
import measure_affect as A  # noqa: E402


@pytest.fixture(autouse=True)
def _private_env(tmp_path, monkeypatch):
    for k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
              "TMPDIR", "JARVIS_HOME"):
        d = tmp_path / "env" / k
        d.mkdir(parents=True)
        monkeypatch.setenv(k, str(d))


def _toy(n=400, d=24, noise=0.02, seed=0):
    """EN words with VAD linear in a hidden direction; ES = rotated EN (W = R)."""
    rng = np.random.default_rng(seed)
    Y = rng.standard_normal((n, d))
    Y /= np.linalg.norm(Y, axis=1, keepdims=True)
    axes = rng.standard_normal((3, d))
    vad = 1 / (1 + np.exp(-(Y @ axes.T)))  # (n, 3) in 0..1, monotone in the projection
    R, _ = np.linalg.qr(rng.standard_normal((d, d)))
    X = Y @ R.T + noise * rng.standard_normal(Y.shape)
    en = [f"en{i}" for i in range(n)]
    es = [f"es{i}" for i in range(n)]
    sp = lambda name, keys, V: M.Space(name, keys, {k: i for i, k in enumerate(keys)},  # noqa: E731
                                       np.asarray(V, np.float32), np.arange(n, 0, -1) * 10)
    lex_en = {w: vad[i] for i, w in enumerate(en)}
    lex_es = {es[i]: dict(vad=vad[i], sources=[en[i]], untranslated=False) for i in range(n)}
    return sp("es", es, X), sp("en", en, Y), R.astype(np.float32), lex_en, lex_es


def test_word_split_deterministic_and_disjoint():
    words = [f"w{i}" for i in range(100)]
    tr, te = A.word_split(words)
    tr2, te2 = A.word_split(reversed(words))
    assert tr == tr2 and te == te2 and not (tr & te) and len(te) == 20 and len(tr) == 80


def test_ridge_recovers_linear_target():
    rng = np.random.default_rng(1)
    X = rng.standard_normal((200, 5))
    w0 = np.array([1.0, -2.0, 0.5, 0.0, 3.0])
    w, b = A.ridge(X, X @ w0 + 0.3, 1e-6)
    assert np.allclose(w, w0, atol=1e-4) and b == pytest.approx(0.3, abs=1e-4)


def test_pick_alpha_matches_bruteforce_cv():
    rng = np.random.default_rng(2)
    X = rng.standard_normal((120, 30))
    Y = np.stack([X @ rng.standard_normal(30) + s * rng.standard_normal(120) for s in (0.1, 5, 20)], 1)
    fold = np.random.default_rng(7).permutation(120) % 5
    want = []
    for j in range(3):
        mse = [sum(np.sum((X[fold == f] @ w + b - Y[fold == f, j]) ** 2)
                   for f in range(5) for w, b in [A.ridge(X[fold != f], Y[fold != f, j], a)])
               for a in A.ALPHAS]
        want.append(A.ALPHAS[int(np.argmin(mse))])
    assert A.pick_alpha(X, Y, 7).tolist() == want


def test_axes_valid_and_es_side_through_W():
    src, tgt, W, lex_en, lex_es = _toy()
    tr, te = A.word_split(lex_en)
    axes = A.fit_axes(tgt, lex_en, tr, te)
    for d in A.DIMS:
        assert axes[d]["rho_en_heldout"] > 0.9 and axes[d]["n_test"] == 80
    es = A.es_side(src, W, axes, lex_es, te)
    assert es["n_es_heldout"] == 80
    for d in A.DIMS:
        assert es[d]["rho_es_heldout"] > 0.85
    # without the map, ES vectors live in a rotated frame -> ES-side check collapses
    bad = A.es_side(src, None, axes, lex_es, te)
    assert all(abs(bad[d]["rho_es_heldout"]) < 0.4 for d in A.DIMS)
    rows = A.axis_rows("full", axes, es)
    assert [r["verdict"] for r in rows] == ["usable, cross-lingual"] * 3


def test_axis_verdict_branches():
    ax = {d: dict(alpha=1, n_train=1, n_test=1, rho_en_heldout=v, r_en_heldout=v)
          for d, v in zip(A.DIMS, (0.7, 0.7, 0.3))}
    es = dict(n_es_in_vocab=1, n_es_heldout=1, **{d: dict(rho_es_all=0, rho_es_heldout=v)
                                                    for d, v in zip(A.DIMS, (0.5, 0.2, 0.9))})
    v = [r["verdict"] for r in A.axis_rows("x", ax, es)]
    assert v == ["usable, cross-lingual", "EN-side only (If-regress)", "dropped (If-null, rho_en<0.50)"]


def test_untranslated_es_entries_excluded():
    src, tgt, W, lex_en, lex_es = _toy()
    lex_es["es0"]["untranslated"] = True
    tr, te = A.word_split(lex_en)
    es = A.es_side(src, W, A.fit_axes(tgt, lex_en, tr, te), lex_es, te)
    assert es["n_untranslated_in_vocab"] == 1 and es["n_es_in_vocab"] == 399


def test_shift_zero_for_identity_links_and_sign():
    src, tgt, W, lex_en, lex_es = _toy(noise=0.0)
    tr, te = A.word_split(lex_en)
    axes = A.fit_axes(tgt, lex_en, tr, te)
    links = [("I_001", 0, f"es{i}", f"en{i}") for i in range(10)] + [("I_001", 1, "es0", "en5"),
                                                                       ("I_001", 2, "nope", "en1")]
    cov, S = A.link_shifts(src, tgt, W, axes, links)
    assert cov.tolist() == [True] * 11 + [False] and np.isnan(S[11]).all()
    assert np.allclose(S[:10], 0, atol=1e-4)
    j = 0
    expect = (A.project(tgt.unit_rows([5]), axes["valence"]) -
              A.project(tgt.unit_rows([0]), axes["valence"]))[0]
    assert S[10, j] == pytest.approx(expect, abs=1e-4)


def test_measure_affect_end_to_end_with_replicate():
    src, tgt, W, lex_en, lex_es = _toy()
    src2, tgt2, W2, _, _ = _toy(seed=0, noise=0.03)
    rng = np.random.default_rng(3)
    links = [(f"I_00{c}", r, f"es{i}", f"en{(i + int(rng.integers(0, 3))) % 400}")
             for c in (1, 2) for r in range(3) for i in range(0, 400, 7)]
    res = A.measure_affect(("full", src, tgt, W), [("boot00", src2, tgt2, W2), ("boot01", src2, tgt2, W2)],
                           links, {}, lex_en, lex_es, boot=50, log=lambda *a: None)
    assert len(res["axis_rows"]) == 9 and res["summary"]["usable_dims"] == list(A.DIMS)
    ov = [r for r in res["rows"] if r["scope"] == "overall"]
    assert len(ov) == 3 and all(r["ci_lo"] <= r["mean_shift"] <= r["ci_hi"] for r in ov)
    assert all(r["seed_n"] == 2 and r["seed_sd"] == pytest.approx(0, abs=1e-9) for r in ov)
    assert {r["chapter"] for r in res["chapter_rows"]} == {"I_001", "I_002"}
    conf = res["summary"]["if_confound"]["valence"]
    assert len(res["summary"]["top50"]["valence"]) == 50 and "freq_triggered" in conf
    probe = A.measure_affect(("full", src, tgt, W), [], [], {}, lex_en, lex_es, axes_only=True,
                             log=lambda *a: None)
    assert "rows" not in probe and len(probe["axis_rows"]) == 3


def test_load_nrc_files(tmp_path):
    en = tmp_path / "en.txt"
    en.write_text("happy\t1.000\t0.735\t0.772\nice cream\t0.9\t0.5\t0.5\nsad\t0.052\t0.288\t0.164\n")
    es = tmp_path / "es.txt"
    es.write_text("English Word\tValence\tArousal\tDominance\tSpanish Word\n"
                  "happy\t1.000\t0.735\t0.772\tfeliz\nglad\t0.800\t0.500\t0.600\tfeliz\n"
                  "radio\t0.5\t0.4\t0.5\tradio\nsad\t0.052\t0.288\t0.164\testá triste\n")
    le, ls = A.load_nrc_en(en), A.load_nrc_es(es)
    assert set(le) == {"happy", "sad"}
    assert set(ls) == {"feliz", "radio"} and ls["radio"]["untranslated"]
    assert ls["feliz"]["vad"][0] == pytest.approx(0.9) and ls["feliz"]["sources"] == ["happy", "glad"]


def _toy_summary():
    rho = lambda a, b, c: dict(es_linkset_logfreq=a, es_corpus_logfreq=b, en_corpus_logfreq=c)  # noqa: E731
    conf = dict(valence=dict(spearman_shift_vs_logfreq=rho(-0.1, -0.2, 0.05), freq_triggered=False,
                             top50_frac_nrc_es_artefact=0.5, artefact_triggered=False, top50_unique_pairs=2),
                arousal=dict(spearman_shift_vs_logfreq=rho(0.1, -0.6, 0.0), freq_triggered=True,
                             top50_frac_nrc_es_artefact=0.0, artefact_triggered=False, top50_unique_pairs=1),
                dominance=dict(spearman_shift_vs_logfreq=rho(0.0, 0.0, float("nan")), freq_triggered=False,
                               top50_frac_nrc_es_artefact=1.0, artefact_triggered=True, top50_unique_pairs=1))
    item = lambda es, art: dict(chapter="I_001", row=1, es=es, en="x", shift=0.3, nrc_es=0.1,  # noqa: E731
                                nrc_en=0.9, nrc_es_artefact=art)
    top = dict(valence=[item("grave", True), item("feliz", False)], arousal=[item("feliz", False)],
               dominance=[item("radio", True)])
    return dict(tag="full", usable_dims=list(A.DIMS), if_confound=conf, if_confound_triggered=True, top50=top)


def test_confound_tables_names_branches_and_no_lexicon_scores():
    lex_en = {"grave": np.zeros(3), "x": np.zeros(3)}
    lex_es = {"grave": dict(vad=np.zeros(3), sources=["serious"], untranslated=False),
              "feliz": dict(vad=np.zeros(3), sources=["happy"], untranslated=False),
              "radio": dict(vad=np.zeros(3), sources=["radio"], untranslated=True)}
    rows, top = A.confound_tables(_toy_summary(), lex_en, lex_es)
    by = {r["dim"]: r for r in rows}
    assert by["arousal"]["abs_rho_max"] == pytest.approx(0.6) and by["dominance"]["abs_rho_max"] == 0.0
    assert by["valence"]["dim_branch"] == A.BRANCH_MISS  # 0.5 artefact fraction does not 'dominate'
    assert by["arousal"]["dim_branch"] == by["dominance"]["dim_branch"] == A.BRANCH_HIT
    assert all(r["run_branch"] == A.BRANCH_HIT for r in rows)
    assert [t["artefact_reason"] for t in top] == ["es_is_nrc_en_word", "", "", "untranslated"]
    assert not any(k.startswith("nrc_") and k != "nrc_es_artefact" for t in top for k in t)
    logged = []
    A.log_confound(rows, logged.append)
    assert len(logged) == 4 and "0.600" in logged[1] and logged[-1].endswith(A.BRANCH_HIT)


def test_confound_from_sidecar_writes_tables_without_projection(tmp_path, monkeypatch):
    import json
    monkeypatch.setattr(M, "write_sidecar", lambda p, rows, prov: p.with_suffix(".provenance.json")
                        .write_text(json.dumps(dict(prov, n_rows=len(rows)), default=float)))
    sc = tmp_path / "agg.provenance.json"
    sc.write_text(json.dumps(dict(summary=_toy_summary(), sha256_csv="abc", lexicon={})))
    out = A.confound_from_sidecar(sc, {}, {}, log=lambda *a: None)
    assert [p.name for p in out] == ["agg_confound.csv", "agg_confound_top50.csv"]
    assert all(p.exists() and p.with_suffix(".provenance.json").exists() for p in out)
    assert len(out[1].read_text().strip().splitlines()) == 1 + 4
    sc.write_text(json.dumps(dict(summary=dict(tag="full"))))
    with pytest.raises(SystemExit):
        A.confound_from_sidecar(sc, {}, {}, log=lambda *a: None)


def test_center_offset_rows_and_no_nrc_scores():
    src, tgt, W, lex_en, lex_es = _toy()
    shift = np.random.default_rng(5).standard_normal(24) * 0.6  # global per-language offset
    for sp, sgn in ((src, 1), (tgt, -1)):
        U = sp.unit_rows(np.arange(400)) + sgn * shift.astype(np.float32)
        sp.vectors = U.astype(np.float32)
    links = [("I_001", r, f"es{i}", f"en{i}") for r in range(2) for i in range(0, 400, 5)]
    kw = dict(boot=20, log=lambda *a: None)
    base = A.measure_affect(("f", src, tgt, W), [], links, {}, lex_en, lex_es, **kw)
    cen = A.measure_affect(("f", src, tgt, W), [], links, {}, lex_en, lex_es, center=True, **kw)
    off = {r["dim"]: r["mean_shift"] for r in cen["rows"] if r["scope"] == "offset"}
    assert set(off) == set(A.DIMS) and not any(r["scope"] == "offset" for r in base["rows"])
    assert "offset" not in base["summary"] and cen["summary"]["offset"].keys() == off.keys()
    assert all(x["nrc_es"] is not None for x in base["summary"]["top50"]["valence"])
    assert all("nrc_es" not in x and "nrc_en" not in x for d in A.DIMS
               for x in cen["summary"]["top50"][d])
    bo = {r["dim"]: abs(r["mean_shift"]) for r in base["rows"] if r["scope"] == "overall"}
    co = {r["dim"]: abs(r["mean_shift"]) for r in cen["rows"] if r["scope"] == "overall"}
    assert all(co[d] < bo[d] for d in A.DIMS)
    sp = A.centered_space(src)
    assert np.allclose(np.linalg.norm(sp.vectors, axis=1), 1, atol=1e-4)
    assert np.abs(A.centroid(sp)).max() < 0.05


def test_pair_offset_recovers_global_offset_and_sidecar_free_of_nrc(tmp_path):
    src, tgt, W, lex_en, lex_es = _toy()
    pairs = [(f"es{i}", f"en{i}") for i in range(0, 400, 2)] + [("zz", "en1")]
    kw = dict(log=lambda *a: None)
    r0 = A.pair_offset(("f", src, tgt, W), [], pairs, lex_en, **kw)
    assert [r["scope"] for r in r0["rows"]] == ["pair_offset"] * 3
    assert r0["summary"]["n_covered"] == 200 and r0["summary"]["n_pairs"] == 201
    assert r0["summary"]["if_confound_no_read"] is True  # < 1000 covered
    assert all(abs(r["mean_shift"]) < 0.05 for r in r0["rows"])  # clean rotation: ~0 offset
    shift = np.random.default_rng(5).standard_normal(24).astype(np.float32) * 0.6
    src.vectors = (src.unit_rows(np.arange(400)) + shift).astype(np.float32)
    r1 = A.pair_offset(("f", src, tgt, W), [("r", src, tgt, W), ("s", src, tgt, W)], pairs, lex_en, **kw)
    assert max(abs(r["mean_shift"]) for r in r1["rows"]) > 3 * max(abs(r["mean_shift"]) for r in r0["rows"])
    assert r1["rows"][0]["seed_n"] == 2 and r1["rows"][0]["seed_sd"] == pytest.approx(0, abs=1e-9)
    assert "nrc_es" not in str(r1["summary"])
    f = tmp_path / "p.txt"
    f.write_text("hola hello\nmal  \nadios Bye\n", encoding="utf-8")
    assert A.load_pairs(f) == [("hola", "hello"), ("adios", "bye")]
