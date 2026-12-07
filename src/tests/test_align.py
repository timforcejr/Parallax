"""unit tests: orthogonal Procrustes, CSLS, anchor/vocab helpers (no training)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import align  # noqa: E402


def random_rotation(d: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    return (Q * np.sign(np.diag(R))).astype(np.float32)


def test_procrustes_recovers_exact_rotation():
    d, n = 30, 400
    rng = np.random.default_rng(1)
    X = rng.normal(size=(n, d)).astype(np.float32)
    R = random_rotation(d, seed=2)
    W = align.procrustes(X, X @ R)
    assert np.allclose(W, R, atol=1e-3), np.abs(W - R).max()
    assert np.allclose(W.T @ W, np.eye(d), atol=1e-4)  # orthogonality


def test_procrustes_is_robust_to_small_noise_and_reduces_error():
    d, n = 20, 500
    rng = np.random.default_rng(3)
    X = rng.normal(size=(n, d)).astype(np.float32)
    R = random_rotation(d, seed=4)
    Y = X @ R + 0.05 * rng.normal(size=(n, d)).astype(np.float32)
    W = align.procrustes(X, Y)
    assert np.linalg.norm(X @ W - Y) < np.linalg.norm(X - Y)
    cos = np.sum(align.unit(X @ W) * align.unit(Y), axis=1)
    assert cos.mean() > 0.95


def test_procrustes_rejects_mismatched_shapes():
    with pytest.raises(ValueError):
        align.procrustes(np.zeros((10, 4)), np.zeros((9, 4)))


def test_drift_is_zero_for_a_pure_rotation_and_positive_for_a_perturbed_word():
    d, n = 25, 300
    rng = np.random.default_rng(5)
    X = rng.normal(size=(n, d)).astype(np.float32)
    R = random_rotation(d, seed=6)
    Y = (X @ R).copy()
    Y[0] = rng.normal(size=d)  # word 0 genuinely moved
    W = align.procrustes(X[1:], Y[1:])
    drift = 1.0 - np.sum(align.unit(align.unit(X) @ W) * align.unit(Y), axis=1)
    assert drift[1:].max() < 1e-3
    assert drift[0] > 0.3


def test_csls_demotes_a_hub_that_cosine_would_retrieve():
    """Classic hubness setup: one target point (the "hub") sits near many OTHER
    queries in the retrieval batch, inflating its r_S term, while a second target
    point is near only our test query. Cosine prefers the hub; CSLS must flip it,
    since r_S(m) is m's hubness against the query pool (standard CSLS, not m's
    hubness against other target points)."""
    d = 10
    rng = np.random.default_rng(7)
    hub, isolated = align.unit(np.eye(d)[0][None, :]), align.unit(np.eye(d)[1][None, :])
    M = np.vstack([hub, isolated]).astype(np.float32)
    distractors = align.unit(np.tile(np.eye(d)[0], (40, 1)) + 0.02 * rng.normal(size=(40, d)))
    test_q = align.unit((0.75 * np.eye(d)[0] + 0.66 * np.eye(d)[1])[None, :])
    Q = np.vstack([distractors, test_q]).astype(np.float32)
    cos = Q[-1:] @ M.T
    assert cos[0, 0] > cos[0, 1]                   # cosine prefers the hub (M index 0)
    S = align.csls_scores(Q, M, k=5)
    assert S.shape == (41, 2)
    assert S[-1, 1] > S[-1, 0]                     # CSLS prefers the isolated vector


def _old_buggy_csls(Q, M, k=1):
    """Pre-fix formula: r_T was M-vs-M hubness (excluding self,
    broadcast per M column) and r_S was Q's own top-k mean against M (broadcast
    per Q row) — i.e. it never looked at Q-vs-M or M-vs-Q the way standard CSLS
    requires. Kept here only so the new test can show it diverges."""
    rt = np.empty(M.shape[0], dtype=np.float32)
    for i in range(M.shape[0]):
        s = M[i:i + 1] @ M.T
        kk = min(k + 1, s.shape[1])
        top = np.sort(s[0])[::-1][:kk]
        rt[i] = top[1:kk].mean() if kk > 1 else 0.0
    s_all = Q @ M.T
    kk = min(k, s_all.shape[1])
    rs = np.sort(s_all, axis=1)[:, ::-1][:, :kk].mean(axis=1, keepdims=True)
    return 2.0 * s_all - rt[None, :] - rs


def test_csls_matches_standard_formula_and_diverges_from_the_old_bug():
    """r_S(m) must be m's hubness against Q (the mapped source/query set), not
    against other M points — the pre-fix code computed the target-hubness term
    from M-vs-M instead of M-vs-Q. This 2x2 example has different M-vs-M and
    M-vs-Q neighbourhoods, so the correct and buggy formulas disagree."""
    Q = np.array([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    M = np.array([[1.0, 0.0], [0.60, 0.80]], dtype=np.float32)
    S = align.csls_scores(Q, M, k=1)
    cos = Q @ M.T
    rt = np.array([cos[0].max(), cos[1].max()], dtype=np.float32)              # r_T(q) vs M
    rs = np.array([(M @ Q.T)[0].max(), (M @ Q.T)[1].max()], dtype=np.float32)  # r_S(m) vs Q
    expected = 2.0 * cos - rt[:, None] - rs[None, :]
    assert np.allclose(S, expected, atol=1e-5)
    old = _old_buggy_csls(Q, M, k=1)
    assert not np.allclose(S, old, atol=1e-5)


def test_shared_ranked_orders_by_worst_rank_and_intersects():
    class FakeKV:
        def __init__(self, keys):
            self.index_to_key = list(keys)
            self.key_to_index = {w: i for i, w in enumerate(keys)}

    kvs = {"a": FakeKV(["the", "dog", "cat", "zzz"]), "b": FakeKV(["the", "cat", "dog"])}
    out = align.shared_ranked(kvs, rank_max=4)
    assert out == ["the", "cat", "dog"] or out == ["the", "dog", "cat"]
    assert "zzz" not in out
    assert out[0] == "the"


def test_muse_dictionary_loads_as_es_en_pairs():
    if not (align.MUSE_DICT.exists() and align.MUSE_DICT.stat().st_size > 0):
        pytest.skip("MUSE seed dictionary not on disk")
    pairs = align.load_muse()
    assert len(pairs) > 10_000
    assert ("el", "the") in pairs and ("y", "and") in pairs
    assert all(len(p) == 2 for p in pairs[:100])


# ---------------------------------------------------------------- 

import unicodedata  # noqa: E402


def test_devanagari_key_normalisation_matches_training_tokenizer():
    decomposed = "क़लम"          # क + nukta + लम
    precomposed = "क़लम"               # क़ (U+0958) + लम
    assert align.normalize_src_word(decomposed, "devanagari") == \
        align.normalize_src_word(precomposed, "devanagari")
    assert align.normalize_src_word("दिल्ली‍", "devanagari") == "दिल्ली"  # ZWJ stripped
    assert align.normalize_src_word("काँग", "devanagari") == unicodedata.normalize("NFC", "काँग")
    assert align.normalize_src_word("delhi", "devanagari") is None        # Latin-script key
    assert align.normalize_src_word("}}", "devanagari") is None
    assert align.normalize_src_word("हिन्दी।", "devanagari") is None       # not one token
    assert align.normalize_src_word("Año", "latin") == "año"               # ES unchanged


def test_load_seed_dict_column_orders_and_drops(tmp_path):
    f = tmp_path / "en-hi.txt"
    f.write_text("water\tपानी\nbook\tकिताब\n}}\t}}\nbook\tकिताब\nbad line here\n", encoding="utf-8")
    pairs, st = align.load_seed_dict(f, "en-src", "devanagari")
    assert pairs == [("पानी", "water"), ("किताब", "book")]
    assert st["n_dropped_not_single_token"] == 1 and st["n_lines"] == 4
    g = tmp_path / "hi-en.txt"
    g.write_text("पानी water\n", encoding="utf-8")
    assert align.load_seed_dict(g, "src-en", "devanagari")[0] == [("पानी", "water")]
    with pytest.raises(ValueError):
        align.load_seed_dict(g, "hi-en", "devanagari")


def test_translit_filter_flags_loanwords_not_native_words():
    assert align.is_translit_pair("बेसबॉल", "baseball")
    assert align.is_translit_pair("कंप्यूटर", "computer")
    assert align.is_translit_pair("फ़िल्म", "film")
    assert not align.is_translit_pair("पानी", "water")
    assert not align.is_translit_pair("किताब", "book")
    assert not align.is_translit_pair("निधि", "fund")


def test_freq_split_is_disjoint_and_frequency_ordered():
    class FakeKV:
        def __init__(self, keys):
            self.index_to_key = list(keys)
            self.key_to_index = {w: i for i, w in enumerate(keys)}

    kv = FakeKV(["a", "b", "c", "d", "e"])
    usable = [("d", "x"), ("a", "y"), ("c", "z"), ("a", "w"), ("e", "v"), ("b", "u")]
    tr, te = align.freq_split(kv, usable, 2, 2)
    assert tr == {"a", "b"} and te == ["c", "d"]


def _deva_words(n):
    out = []
    for i in range(n):
        out.append(chr(0x0915 + i % 30) + "ा" + chr(0x0915 + (i // 30) % 30)
                   + "ि" * (i // 900))
    assert len(set(out)) == n
    return out


def test_generalised_cli_end_to_end_on_a_synthetic_rotation(tmp_path, monkeypatch):
    from gensim.models import KeyedVectors
    rng = np.random.default_rng(0)
    n, d = 400, 20
    en_words = [f"w{i}" for i in range(n)]
    hi_words = _deva_words(n)
    E = rng.normal(size=(n, d)).astype(np.float32)
    R = random_rotation(d, seed=9)
    for name, words, V in (("enmod", en_words, E), ("himod", hi_words, E @ R.T)):
        (tmp_path / "m" / name).mkdir(parents=True)
        kv = KeyedVectors(vector_size=d)
        kv.add_vectors(words, V)
        kv.save(str(tmp_path / "m" / name / "full.kv"))
    full = tmp_path / "en-hi.txt"
    full.write_text("".join(f"{e}\t{h}\n" for e, h in zip(en_words, hi_words)), encoding="utf-8")
    trn, tst = tmp_path / "hi-en.0-5000.txt", tmp_path / "hi-en.5000-6500.txt"
    trn.write_text("".join(f"{h}\t{e}\n" for e, h in zip(en_words[:200], hi_words[:200])),
                   encoding="utf-8")
    tst.write_text("".join(f"{h}\t{e}\n" for e, h in zip(en_words[300:350], hi_words[300:350])),
                   encoding="utf-8")
    out = tmp_path / "hi_align.csv"
    monkeypatch.setattr(sys, "argv", [
        "align.py", "crosslingual", "--src", "himod", "--tgt", "enmod", "--script", "devanagari",
        "--variant-tag", "hi", "--seed-dict", str(full), "--std-train", str(trn),
        "--std-test", str(tst), "--train", "150", "--test", "50", "--pool", "400",
        "--model-dir", str(tmp_path / "m"), "--align-dir", str(tmp_path / "a"), "--out", str(out)])
    monkeypatch.setattr(align, "write_sidecar", lambda path, rows, **kw: None)  # no git/gensim IO
    align.main()
    import csv as _csv
    rows = list(_csv.DictReader(out.open()))
    got = {(r["protocol"], r["subset"]): r for r in rows}
    for proto in ("d13-freqslice", "muse-std"):
        r = got[(proto, "all")]
        assert r["variant_tag"] == "A-hi" and float(r["p1_nn"]) == 1.0
        assert r["n_test_words"] == "50"
    W = np.load(tmp_path / "a" / "W_himod_to_enmod.npz")["W"]
    assert np.allclose(W, R, atol=1e-3)      # E R^T R = E: recovers R


def test_crosslingual_defaults_keep_the_dict_es_path(monkeypatch):
    called = {}
    monkeypatch.setattr(align, "cmd_crosslingual_generic", lambda a: called.setdefault("gen", a))
    monkeypatch.setattr(align, "load_kv", lambda p: (_ for _ in ()).throw(RuntimeError("es-path")))
    monkeypatch.setattr(sys, "argv", ["align.py", "crosslingual"])
    with pytest.raises(RuntimeError, match="es-path"):
        align.main()
    assert "gen" not in called


def test_nn_jaccard_stability_reads_boots_from_the_given_root(tmp_path, monkeypatch):
    """--stability-dir: stability comes from `root`'s bootstraps, not ERA_DIR's."""
    from gensim.models import KeyedVectors
    rng = np.random.default_rng(0)
    words = [f"w{i}" for i in range(30)]
    base = rng.normal(size=(30, 16)).astype(np.float32)
    for b in range(2):
        kv = KeyedVectors(vector_size=16)
        kv.add_vectors(words, base)  # identical boots -> Jaccard 1.0
        (tmp_path / "stab" / "c").mkdir(parents=True, exist_ok=True)
        kv.save(str(tmp_path / "stab" / "c" / f"boot{b:02d}.kv"))
    monkeypatch.setattr(align, "ERA_DIR", tmp_path / "empty")  # no boots here
    assert not any(align.nn_jaccard_stability("c", words, topk=5).values())
    s = align.nn_jaccard_stability("c", words, topk=5, root=tmp_path / "stab")
    assert set(s) == set(words) and all(v == pytest.approx(1.0) for v in s.values())


# ---------------------------------------------------------------- S-2 / S-5

def test_embedding_records_file_dir_and_missing(tmp_path):
    import hashlib
    f = tmp_path / "a.vec"
    f.write_bytes(b"abc")
    d = tmp_path / "cell"
    d.mkdir()
    (d / "full.kv").write_bytes(b"xyz")
    recs = align.embedding_records([f, d, tmp_path / "nope", f])  # dup dropped
    assert [r["sha256"] for r in recs] == [hashlib.sha256(b"abc").hexdigest(),
                                           hashlib.sha256(b"xyz").hexdigest(), None]
    assert recs[0]["mtime"] == f.stat().st_mtime and recs[2]["mtime"] is None
    assert recs[1]["sha256_of"].endswith("full.kv") and set(recs[0]) >= {"path", "mtime", "sha256"}


def test_variant_c_misses_match_bli_hits_and_order():
    from gensim.models import KeyedVectors
    import bli_misses as bm
    rng = np.random.default_rng(0)
    tw = [f"t{i}" for i in range(30)]
    sw = [f"s{i}" for i in range(20)]
    T = rng.normal(size=(30, 16)).astype(np.float32)
    S = T[:20] + 0.01 * rng.normal(size=(20, 16)).astype(np.float32)
    S[[3, 7, 11]] = rng.normal(size=(3, 16))  # force misses
    kt, ks = KeyedVectors(16), KeyedVectors(16)
    kt.add_vectors(tw, T)
    ks.add_vectors(sw, S)
    gold = {w: {f"t{i}"} for i, w in enumerate(sw)}
    hn, hc, cs_w, nn_w, _ = bm.variant_c_detail(ks, kt, sw, gold, 30)
    rn, rc, _ = align.bli_hits(ks, kt, None, sw, gold, 30)
    assert (hc == rc).all() and (hn == rn).all() and not hc.all()
    rows = bm.top_misses(ks, sw, gold, hc, cs_w, nn_w, 2)
    assert len(rows) == min(2, int((~hc).sum()))
    ranks = [r["src_vocab_rank"] for r in rows]
    assert ranks == sorted(ranks) and all(r["csls_top1"] not in r["gold"].split("|") for r in rows)
