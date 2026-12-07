"""tests: zh verse join (fail-closed) and verse-match logic. Run with the NLPctx or NLP python."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import zh_verse_join as J  # noqa: E402
import xai_verse_match as X  # noqa: E402

HAVE = (J.ZH_DIR / "verse_join_manifest.json").exists() and (J.ZH_DIR / "verse_join.json").exists()


def test_parse_vpl_duplicate_and_garbage(tmp_path):
    p = tmp_path / "a.txt"
    p.write_text("GEN 1:1 a\nGEN 1:1 b\n", encoding="utf-8")
    with pytest.raises(J.JoinError):
        J.parse_vpl(p)
    p.write_text("not a verse line\n", encoding="utf-8")
    with pytest.raises(J.JoinError):
        J.parse_vpl(p)
    p.write_text("GEN 1:1 hello \nGEN 1:2 world\n", encoding="utf-8")
    assert J.parse_vpl(p) == {"GEN 1:1": "hello", "GEN 1:2": "world"}


def test_sha_mismatch_fails_closed(tmp_path):
    (tmp_path / "f.txt").write_text("x")
    entry = {"files": [{"path": "f.txt", "sha256": "0" * 64}], "archive": {"path": "f.txt", "sha256": "0" * 64}}
    with pytest.raises(J.JoinError):
        J._verify_files(entry, tmp_path)


@pytest.mark.skipif(not HAVE, reason="join not built")
def test_real_join_counts_and_ids():
    join = J.load_join()
    mf = json.loads((J.ZH_DIR / "verse_join_manifest.json").read_text())
    assert len(join) == mf["joined"] == 30933
    assert join["GEN 1:1"]["en"].startswith("In the beginning")
    assert "神" in join["GEN 1:1"]["zh"]
    assert "NUM 1:21" not in join and "NUM 1:20" not in join  # merged CUV verse dropped
    assert all(v["en"] and v["zh"] for v in join.values())


@pytest.mark.skipif(not HAVE, reason="join not built")
def test_load_join_detects_tamper(tmp_path):
    for n in ("verse_join.json", "verse_join_manifest.json"):
        (tmp_path / n).write_bytes((J.ZH_DIR / n).read_bytes())
    (tmp_path / "verse_join.json").write_text("{}")
    with pytest.raises(J.JoinError):
        J.load_join(tmp_path)


def test_split_is_chapter_level_and_deterministic():
    keys = [f"GEN {c}:{v}" for c in range(1, 40) for v in range(1, 5)]
    a, b = X.zh_chapter_split(keys), X.zh_chapter_split(keys)
    assert a == b and not set(a["dev"]) & set(a["test"]) and a["dev"] and a["test"]
    assert len(a["dev"]) + len(a["test"]) == 39


def test_negatives_properties():
    pool = {f"{b} {c}:{v}": f"text {b} {c} {v} " * (1 + (c * v) % 5)
            for b in ("GEN", "EXO") for c in range(1, 4) for v in range(1, 6)}
    anchors = [dict(key=k, chap=X.chap_of(k), en="e", tgt=t, split="test") for k, t in pool.items()]
    negs = X.make_negatives(anchors, pool, "hi")
    assert negs == X.make_negatives(anchors, pool, "hi")  # deterministic
    for a, n in zip(anchors, negs):
        assert X.chap_of(n["adjacent"][0]) == a["chap"] and n["adjacent"][0] != a["key"]
        assert X.book_of(n["samebook_len"][0]) == X.book_of(a["key"]) and X.chap_of(n["samebook_len"][0]) != a["chap"]
        assert X.book_of(n["otherbook"][0]) != X.book_of(a["key"])
        assert n["garbled"][1] != a["tgt"]


def test_auc_win_and_bootstrap():
    pos = np.array([.9, .8, .7, .6]); neg = np.array([.1, .2, .75, .3])
    assert X.auc(pos, neg) == pytest.approx(np.mean([[p > n for n in neg] for p in pos]))
    assert X.win_rate(pos, neg) == pytest.approx(.75)
    assert X.win_rate(np.array([.5]), np.array([.5])) == .5
    rng = np.random.default_rng(1)
    p = rng.normal(1, 1, 400); n = rng.normal(0, 1, 400)
    r = X.chapter_bootstrap(p, n, np.repeat(np.arange(40), 10), B=200)
    assert r["auc_lo"] < r["auc"] < r["auc_hi"] and r["n_chapters"] == 40
    r0 = X.chapter_bootstrap(rng.normal(0, 1, 400), rng.normal(0, 1, 400), np.repeat(np.arange(40), 10), B=200)
    assert r0["auc_lo"] < .5 < r0["auc_hi"]
