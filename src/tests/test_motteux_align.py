"""tests: pure-python parts of src/motteux_align.py (Motteux parser, chapter
blocks, ES-token keys, id parsing, yield) -- no LaBSE/vecalign/eflomal, so this
runs under the default `NLP` pytest."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import motteux_align as m  # noqa: E402
import quixote_align as qa  # noqa: E402

BODY = """Contents line I. Something 1

CHAPTER I.

_The quality of Don Quixote._


In a certain village.[1] He read books.

[Illustration: DON QUIXOTE. P. 96.]

[1] A footnote that must go.

CHAPTER II.

_Which treats of the first sally._

He rode out. Sancho followed.

[Illustration: Finis.]

LONDON: PUBLISHER CATALOGUE. Book list.
"""


def test_split_motteux_titles_footnotes_illustrations():
    chs = m.split_motteux(BODY)
    assert [c.key for c in chs] == ["M_001", "M_002"]
    assert chs[0].title == "The quality of Don Quixote."
    assert chs[0].paragraphs == ["In a certain village. He read books."]
    for c in chs:
        qa.sentence_split_chapter(c, "en")
    assert chs[0].sentences == ["In a certain village.", "He read books."]
    assert chs[1].sentences == ["He rode out.", "Sancho followed."]  # catalogue after Finis dropped


def test_build_blocks_merges_overlaps_and_skips_cut_chapters():
    # 4 Motteux x 6 ES chapters: M0->E0, M1->E1+E2, M2->E2 (overlap with M1), M3->E4; E3, E5 cut
    v = np.zeros((4, 6), dtype=int)
    v[0, 0] = 10
    v[1, 1], v[1, 2] = 8, 6
    v[2, 2] = 9
    v[3, 4] = 12
    v[3, 0] = 1  # stray vote below threshold
    blocks = m.build_blocks(v, min_votes=3, min_share=0.1)
    assert blocks == [{"mot": [0], "es": [0]}, {"mot": [1, 2], "es": [1, 2]}, {"mot": [3], "es": [4]}]


def test_build_blocks_crossing_spans_merge_monotone():
    v = np.zeros((2, 3), dtype=int)
    v[0, 1] = 5
    v[1, 0] = 5  # M1 maps before M0 -> must merge into one block
    assert m.build_blocks(v) == [{"mot": [0, 1], "es": [0, 1]}]


def test_build_blocks_unlinked():
    v = np.zeros((2, 2), dtype=int)
    v[0, 0] = 5
    out = m.build_blocks(v)
    assert out[0] == {"mot": [0], "es": [0]} and out[-1] == {"unlinked_mot": [1]}


def test_chapter_votes_nearest_neighbour():
    e = [np.eye(4)[:2], np.eye(4)[2:]]
    mo = [np.eye(4)[[0, 1]], np.eye(4)[[3]], np.full((1, 4), 0.1)]
    votes, n_vote, n_tot = m.chapter_votes(mo, e, min_cos=0.5)
    assert votes.tolist() == [[2, 0], [0, 1], [0, 0]] and (n_vote, n_tot) == (3, 4)


class _Ch:
    def __init__(self, sents):
        self.sentences = sents


def test_es_token_keys_match_joined_tokenization():
    from quixote_wordalign import tokenize
    es = {"I_001": _Ch(["En un lugar de la Mancha.", "¿Quién es?"]), "I_002": _Ch(["Sancho dijo: sí."])}
    refs = [("I_001", 1), ("I_002", 0)]
    text, toks = m.es_token_keys(refs, es)
    assert text == "¿Quién es? Sancho dijo: sí."
    ref = tokenize(text)
    assert [(t["lower"], t["start"], t["end"]) for t in toks] == [(t["lower"], t["start"], t["end"]) for t in ref]
    assert [(t["es_chapter"], t["es_sent"], t["es_tok"]) for t in toks] == [
        ("I_001", 1, 0), ("I_001", 1, 1), ("I_002", 0, 0), ("I_002", 0, 1), ("I_002", 0, 2)]


def test_parse_ids_and_yield():
    assert m.parse_ids("I_012:3,I_013:0") == [("I_012", 3), ("I_013", 0)]
    assert m.parse_ids("") == []

    class C:
        def __init__(self, key, n):
            self.key, self.part, self.sentences = key, key.split("_")[0], ["x"] * n
    es = [C("I_001", 3), C("II_045", 2)]
    pairs = [{"es_ids": "I_001:0,I_001:1", "en_ids": "M_001:0"}, {"es_ids": "I_001:2", "en_ids": ""},
             {"es_ids": "II_045:0", "en_ids": "M_050:1"}]
    y = m.yield_stats(pairs, es)
    assert (y["es_aligned"], y["es_sentences"], y["yield"]) == (3, 5, 0.6)
    assert y["yield_excl_II_045"] == round(2 / 3, 4)
    assert y["by_part"]["II"] == {"aligned": 1, "total": 2, "yield": 0.5}
