"""unit tests: T-M split builder (build_tm) is pure and deterministic — no models
loaded, no I/O."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import tm_dict  # noqa: E402


def _counts(words_with_counts):
    return dict(words_with_counts)


def test_eligibility_requires_k_in_es_and_all_three_en_cells():
    pairs = [("gato", "cat"), ("perro", "dog"), ("rara", "rare")]
    es_counts = _counts([("gato", 100), ("perro", 100), ("rara", 10)])  # rara below k
    en = {"en1600": _counts([("cat", 100), ("dog", 40)]),   # dog fails en1600
          "en1885": _counts([("cat", 100), ("dog", 100)]),
          "enmod": _counts([("cat", 100), ("dog", 100)])}
    r = tm_dict.build_tm(pairs, es_counts, en, k=50)
    assert r["eligible_words"] == ["gato"]  # perro fails EN1600, rara fails ESmod
    assert r["gold"] == {"gato": ["cat"]}


def test_every_fifth_by_frequency_is_test_1_indexed():
    # 12 eligible ES words, descending ESmod frequency exactly 12, 11, ..., 1
    words = [f"es{i}" for i in range(12)]
    pairs = [(w, f"en{i}") for i, w in enumerate(words)]
    es_counts = {w: 100 - i for i, w in enumerate(words)}  # es0 most frequent
    en_counts = {f"en{i}": 100 for i in range(12)}
    en = {c: dict(en_counts) for c in ("en1600", "en1885", "enmod")}
    r = tm_dict.build_tm(pairs, es_counts, en, k=1)
    assert r["eligible_words"] == words  # already in descending-frequency order
    # 1-indexed positions 5 and 10 -> es4, es9
    assert r["stats"]["n_test_words"] == 2
    test_es = {a for a, _ in r["test_pairs"]}
    assert test_es == {"es4", "es9"}
    train_es = {a for a, _ in r["train_pairs"]}
    assert train_es == set(words) - {"es4", "es9"}


def test_gold_identical_for_all_three_targets_by_construction():
    # gold only depends on the shared eligibility filter, not on any one EN cell
    pairs = [("uno", "one"), ("uno", "single")]
    es_counts = {"uno": 100}
    en = {c: {"one": 100, "single": 100} for c in ("en1600", "en1885", "enmod")}
    r = tm_dict.build_tm(pairs, es_counts, en, k=50)
    assert r["gold"]["uno"] == ["one", "single"]


def test_deterministic_across_repeated_calls():
    pairs = [(f"w{i}", f"e{i}") for i in range(23)]
    es_counts = {f"w{i}": 1000 - i for i in range(23)}
    en_counts = {f"e{i}": 1000 for i in range(23)}
    en = {c: dict(en_counts) for c in ("en1600", "en1885", "enmod")}
    r1 = tm_dict.build_tm(pairs, es_counts, en, k=1)
    r2 = tm_dict.build_tm(pairs, es_counts, en, k=1)
    assert r1 == r2


def test_train_test_disjoint_and_cover_all_eligible_words():
    pairs = [(f"w{i}", f"e{i}") for i in range(37)]
    es_counts = {f"w{i}": 1000 - i for i in range(37)}
    en_counts = {f"e{i}": 1000 for i in range(37)}
    en = {c: dict(en_counts) for c in ("en1600", "en1885", "enmod")}
    r = tm_dict.build_tm(pairs, es_counts, en, k=1)
    train_es = {a for a, _ in r["train_pairs"]}
    test_es = {a for a, _ in r["test_pairs"]}
    assert train_es.isdisjoint(test_es)
    assert train_es | test_es == set(r["eligible_words"])
