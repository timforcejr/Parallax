"""Tests for src/train_embed_gpu.py.

The subword-hash tests need gensim (run under the NLP interpreter); the
end-to-end `prepare`+`train` test needs torch + a GPU and skips otherwise.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import train_embed_gpu as tg  # noqa: E402

WORDS = ["the", "quixote", "a", "molino", "caballero", "ñandú", "x", "supercalifragilistic"]


def test_hash_matches_gensim():
    gs = pytest.importorskip("gensim.models.fasttext")
    # gensim enumerates n-grams start-major, we enumerate length-major: the
    # multiset of ngrams (and therefore of bucket ids) must match, not the order.
    for w in WORDS:
        assert sorted(tg.compute_ngrams(w, 3, 6)) == sorted(gs.compute_ngrams(w, 3, 6)), w
        mine = sorted(tg.ngram_hashes(w, 3, 6, 2_000_000))
        theirs = sorted(gs.ft_ngram_hashes(w, 3, 6, 2_000_000))
        assert mine == theirs, f"hash differs for {w!r}: {mine[:3]} vs {theirs[:3]}"


def test_build_bags_layout():
    flat, off = tg.build_bags(["ab", "cd"], 3, 6, 1000)
    assert off[0] == 0 and len(off) == 3
    assert flat[0] == 0 and flat[off[1]] == 1          # word row first in each bag
    assert (flat[1:off[1]] >= 2).all()                 # n-gram rows live above V


def test_subsample_and_negtable_math():
    counts = np.array([100.0, 10.0, 1.0])
    thr = 1e-4 * counts.sum()
    keep = np.clip((np.sqrt(counts / thr) + 1.0) * (thr / counts), 0, 1)
    assert keep[0] < keep[1] < keep[2] <= 1.0
    assert np.clip((np.sqrt(1 / 1e9) + 1) * 1e9 / 1, 0, 1) == 1.0  # rare word: keep all


@pytest.mark.slow
def test_end_to_end_tiny(tmp_path):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("no GPU")
    corpus = tmp_path / "c.txt"
    rng = np.random.default_rng(0)
    vocab = [f"w{i}" for i in range(50)]
    lines = [" ".join(rng.choice(vocab, 400)) for _ in range(50)]
    corpus.write_text("\n".join(lines))
    prep = tmp_path / "prep"
    tg.prepare(tg.build_parser().parse_args(
        ["prepare", "--corpus", str(corpus), "--prep", str(prep), "--min-count", "1"]))
    args = tg.build_parser().parse_args(
        ["train", "--prep", str(prep), "--out", str(tmp_path / "m"), "--tag", "t",
         "--dim", "32", "--epochs", "2", "--batch-centers", "4096",
         "--chunk-tokens", "100000", "--no-kv"])
    meta = tg.train(args)
    assert meta["pairs_total"] > 0
    assert meta["n_nonfinite_vectors"] == 0
    v = np.load(tmp_path / "m" / "t.vecs.npy")
    assert v.shape == (meta["vocab_size"], 32) and np.isfinite(v).all()
