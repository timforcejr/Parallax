"""unit tests: textdir reader + bootstrap resampler (no training)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import preprocess  # noqa: E402
import train_embed  # noqa: E402


def test_iter_text_dir_reads_every_file(tmp_path):
    for i in range(3):
        (tmp_path / f"f{i}.txt").write_text(f"word{i} " * 10 + "\n")
    (tmp_path / "skip.dat").write_text("ignored\n")
    docs = list(preprocess.iter_text_dir(tmp_path))
    assert len(docs) == 3
    assert all(f"word{i}" in "".join(docs) for i in range(3))
    assert "ignored" not in "".join(docs)


def test_iter_text_dir_fails_loud_on_empty_dir(tmp_path):
    try:
        list(preprocess.iter_text_dir(tmp_path))
    except SystemExit as e:
        assert "no files matching" in str(e)
    else:
        raise AssertionError("empty directory must abort, not yield nothing")


def test_bootstrap_hits_token_budget_and_varies_by_seed(tmp_path):
    corpus = tmp_path / "c.txt"
    corpus.write_text("".join(f"{' '.join(f'w{i}_{j}' for j in range(100))}\n" for i in range(200)))
    a, b = tmp_path / "a.txt", tmp_path / "b.txt"
    ma = train_embed.write_bootstrap(corpus, a, 5_000, seed=1)
    mb = train_embed.write_bootstrap(corpus, b, 5_000, seed=2)
    assert ma["corpus_tokens"] == 200 * 100
    assert 5_000 <= ma["boot_tokens_drawn"] < 5_000 + 200      # budget + at most one line
    assert a.read_text() != b.read_text()                      # different draw per seed
    mc = train_embed.write_bootstrap(corpus, tmp_path / "c2.txt", 5_000, seed=1)
    assert mc["boot_tokens_drawn"] == ma["boot_tokens_drawn"]  # reproducible
