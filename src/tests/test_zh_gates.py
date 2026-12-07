"""tests for src/zh_gates.py (toy fixtures only)."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zh_gates as G  # noqa: E402

# toy segmenter: tokens separated by '|' ; keeps tokenizer path identical otherwise
SEG = lambda s: s.replace("|", " ")


def test_muse_space_separated_and_multi_token_drop(tmp_path):
    p = tmp_path / "zh-en.txt"
    p.write_text("猫 cat\n知|识 knowledge\n狗 Dog\nbad_line_three cols x\n", encoding="utf-8")
    pairs, st = G.load_muse_zh(p, normalize=SEG)
    assert pairs == [("猫", "cat"), ("狗", "dog")]
    assert st["dropped_not_single_token"] == 1 and st["dropped_malformed"] == 1
    assert st["examples_multi"] == ["知|识"]


def test_muse_real_jieba_multi_token():
    pytest.importorskip("jieba")
    pytest.importorskip("opencc")
    assert G.single_token("猫") == "猫"
    assert G.single_token("猫和狗") is None


def test_stopword_filtering_and_pin(tmp_path):
    f = tmp_path / "sw.json"
    f.write_text(json.dumps(["的", "了", "不|是"]), encoding="utf-8")
    sha = G.sha256_file(f)
    stop, info = G.load_stopwords(f, sha, normalize=SEG)
    assert stop == {"的", "了"} and info["n_listed"] == 3 and info["sha256"] == sha
    probes = G.probe_set(["的", "猫", "了", "狗"], stop)
    assert probes == ["猫", "狗"]
    with pytest.raises(SystemExit):
        G.load_stopwords(f, "0" * 64, normalize=SEG)
    assert G.load_stopwords(None, None)[0] is None


def test_oov_toy_verse_pair():
    join = {"A 1:1": {"zh": "猫|狗|鱼", "en": "cat dog fish fish"},
            "A 1:2": {"zh": "猫", "en": "cat"}}
    zt = lambda t: G.zh_tokens(t, SEG)
    r = G.verse_oov(join, {"猫", "狗"}, {"cat", "dog", "fish"}, zh_tok=zt)
    assert r["zh_tokens"] == 4 and r["zh_oov_tokens"] == 1 and r["zh_oov"] == 0.25
    assert r["en_oov"] == 0.0 and r["n_verses"] == 2


def test_fail_closed_bad_muse_hash(tmp_path):
    (tmp_path / "a.txt").write_text("猫 cat\n")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"files": [{"file": "data/raw/muse/a.txt", "sha256": "0" * 64}]}))
    with pytest.raises(SystemExit):
        G.verify_muse(tmp_path, ["a.txt"])
    good = G.sha256_file(tmp_path / "a.txt")
    (tmp_path / "manifest.json").write_text(json.dumps(
        {"files": [{"file": "x/a.txt", "sha256": good}]}))
    assert G.verify_muse(tmp_path, ["a.txt"]) == {"a.txt": good}
    with pytest.raises(SystemExit):
        G.verify_muse(tmp_path, ["missing.txt"])


def test_fail_closed_missing_stats_and_join(tmp_path):
    with pytest.raises(SystemExit):
        G.check_jieba_version(tmp_path / "nope.json")
    import jieba
    s = tmp_path / "s.json"
    s.write_text(json.dumps({"zh_tools": {"jieba_version": "0.0"}}))
    with pytest.raises(SystemExit):
        G.check_jieba_version(s)
    s.write_text(json.dumps({"zh_tools": {"jieba_version": jieba.__version__}}))
    assert G.check_jieba_version(s) == jieba.__version__


def test_csls_p1_and_if_null():
    from gensim.models import KeyedVectors
    rng = np.random.default_rng(0)
    d, n = 16, 60
    zw = [f"z{i}" for i in range(n)]
    ew = [f"e{i}" for i in range(n)]
    X = rng.normal(size=(n, d)).astype("float32")
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    skv = KeyedVectors(d); skv.add_vectors(zw, X)
    tkv = KeyedVectors(d); tkv.add_vectors(ew, (X @ Q).astype("float32"))
    pairs = list(zip(zw, ew))
    with pytest.raises(SystemExit):   # < 1000 usable test pairs -> stop
        G.csls_p1(skv, tkv, pairs[:50], pairs[50:], pool=100)
    old = G.MIN_TEST_PAIRS
    G.MIN_TEST_PAIRS = 5
    try:
        r = G.csls_p1(skv, tkv, pairs[:50], pairs[50:], pool=100)
    finally:
        G.MIN_TEST_PAIRS = old
    assert r["n_usable_test_pairs"] == 10 and r["p1_csls"] >= 0.9


def test_boot_overlap_replays_draw():
    counts = np.full(1000, 10, dtype=np.int32)
    o = G.boot_line_overlap(counts, [1000, 1001, 1002], 20000)
    assert set(o["pairs"]) == {"0-1", "0-2", "1-2"}
    assert 0 < o["pairs"]["0-1"]["jaccard"] < 1
    assert o["pairs"]["0-1"]["distinct_a"] <= 2000 + 1
    # meta absent -> null + note, not a guess
    assert all(c["match"] is None and c["meta_boot_lines"] is None for c in o["replay_check"])
    assert "not verified" in o["note"]


def test_boot_overlap_checked_against_toy_meta():
    counts = np.full(1000, 10, dtype=np.int32)
    seeds = [1000, 1001]
    replay = G.boot_line_overlap(counts, seeds, 20000)["replay_check"]
    good = [c["replayed_lines"] for c in replay]
    o = G.boot_line_overlap(counts, seeds, 20000, good)
    assert [c["match"] for c in o["replay_check"]] == [True, True]
    assert o["pairs"] is not None and o["note"] is None
    bad = G.boot_line_overlap(counts, seeds, 20000, [good[0], good[1] + 1])
    assert bad["replay_check"][1]["match"] is False and bad["pairs"] is None
    assert "withheld" in bad["note"]
    part = G.boot_line_overlap(counts, seeds, 20000, [good[0], None])
    assert part["replay_check"][1]["match"] is None and part["pairs"] is not None


def test_default_pool_matches_hindi_and_parser():
    import inspect
    assert G.DEFAULT_POOL == 100_000
    assert inspect.signature(G.csls_p1).parameters["pool"].default == 100_000
    a = G.build_parser().parse_args(["align"])
    assert a.pool == 100_000


def test_train_test_key_overlap_dropped_and_logged():
    from gensim.models import KeyedVectors
    rng = np.random.default_rng(0)
    d, n = 16, 60
    zw = [f"z{i}" for i in range(n)]
    ew = [f"e{i}" for i in range(n)]
    X = rng.normal(size=(n, d)).astype("float32")
    Q, _ = np.linalg.qr(rng.normal(size=(d, d)))
    skv = KeyedVectors(d); skv.add_vectors(zw, X)
    tkv = KeyedVectors(d); tkv.add_vectors(ew, (X @ Q).astype("float32"))
    pairs = list(zip(zw, ew))
    train = pairs[:50] + [("z55", "e1"), ("z56", "e2")]   # keys also in test
    old = G.MIN_TEST_PAIRS
    G.MIN_TEST_PAIRS = 5
    try:
        r = G.csls_p1(skv, tkv, train, pairs[50:], pool=100)
    finally:
        G.MIN_TEST_PAIRS = old
    ov = r["train_test_key_overlap"]
    assert ov["keys"] == ["z55", "z56"] and ov["n_keys"] == 2 and ov["n_train_pairs_dropped"] == 2
    assert r["n_train_pairs"] == 50 and r["pool_requested"] == 100


def test_sidecar_rule5_shape_and_variant_c_not_run(tmp_path):
    f = tmp_path / "emb.kv"
    f.write_bytes(b"x")
    out = tmp_path / "zh_gates.csv"
    G.merge_csv(out, dict(gate="Variant-C", metric="m", note=G.VARIANT_C_NOTE))
    row = G._gate_row("G-H3", "m", 0.4, ">=", 5)
    G.write_outputs(out, tmp_path / "run", "G-H3", row, dict(
        embeddings=[str(f)], corpus_roots=["data/clean/zhmod.txt"], seed_dictionary=["a"]))
    sc = json.loads(out.with_suffix(".provenance.json").read_text())
    for k in ("embeddings", "corpus_roots", "seed_dictionary", "git_hash", "argv",
              "gensim_version", "variant_tag", "eval_script", "interpreter", "timestamp"):
        assert k in sc
    e = sc["embeddings"][0]
    assert set(e) == {"path", "mtime", "sha256"} and e["sha256"] == G.sha256_file(f)
    assert "not run" in sc["variant_c"]
    import csv
    rows = {r["gate"]: r for r in csv.DictReader(out.open())}
    assert "not run" in rows["Variant-C"]["note"] and "G-H3" in rows


def test_stability_identical_models_is_one():
    from gensim.models import KeyedVectors
    rng = np.random.default_rng(1)
    words = [f"w{i}" for i in range(80)]
    kv = KeyedVectors(8); kv.add_vectors(words, rng.normal(size=(80, 8)).astype("float32"))
    m = G.stability([kv, kv, kv], words[:10], words, 5)
    assert np.allclose(m, 1.0)


def test_csv_merge_rows(tmp_path):
    p = tmp_path / "g.csv"
    G.merge_csv(p, G._gate_row("G-H3", "m", 0.4, ">=", 5))
    G.merge_csv(p, G._gate_row("G-H1", "m", 0.1, "<", 5))
    G.merge_csv(p, G._gate_row("G-H3", "m", 0.2, ">=", 5))
    import csv
    rows = list(csv.DictReader(p.open()))
    assert [r["gate"] for r in rows] == ["G-H1", "G-H3"]
    assert rows[0]["met"] == "True" and rows[1]["met"] == "False"
