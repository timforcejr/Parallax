"""tests: tokenizer/offsets, GDFA symmetrisation, content/function tagging,
freq banding -- pure-python parts of src/quixote_wordalign.py only (no
eflomal/simalign/torch), so this runs under the default `NLP` pytest.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quixote_wordalign as w  # noqa: E402


def test_tokenize_offsets_roundtrip():
    text = "¡Hola, don Quijote! ¿Cómo estás?"
    toks = w.tokenize(text)
    for t in toks:
        assert text[t["start"]:t["end"]] == t["text"]
    assert [t["lower"] for t in toks] == ["hola", "don", "quijote", "cómo", "estás"]


def test_tokenize_english_apostrophe():
    toks = w.tokenize("Sancho's ass didn't move.")
    assert [t["text"] for t in toks] == ["Sancho's", "ass", "didn't", "move"]


def test_is_content_es_en():
    assert w.is_content("caballero", "es") is True
    assert w.is_content("de", "es") is False
    assert w.is_content("knight", "en") is True
    assert w.is_content("the", "en") is False


def test_parse_pharaoh():
    assert w.parse_pharaoh("0-1 1-2 2-4\n") == {(0, 1), (1, 2), (2, 4)}
    assert w.parse_pharaoh("\n") == set()
    assert w.parse_pharaoh("") == set()


def test_grow_diag_final_and_superset_of_intersection():
    # (0,0) is the only seed (in both fwd and rev); (1,1) is fwd-only but a
    # diagonal neighbour of the seed with both endpoints still unaligned, so
    # grow-diag should pull it in even though it's not in the intersection.
    fwd = {(0, 0), (1, 1)}
    rev = {(0, 0)}
    sym = w.grow_diag_final_and(fwd, rev, n_src=3, n_trg=3)
    inter = fwd & rev
    assert inter <= sym
    assert (1, 1) in sym


def test_grow_diag_final_and_final_and_recovers_unaligned():
    # (3,3) is not diagonally adjacent to the only seed (0,0), so grow-diag
    # never reaches it; the final-and pass should still attach it since both
    # 3 (src) and 3 (trg) are otherwise completely unaligned.
    fwd = {(0, 0), (3, 3)}
    rev = {(0, 0)}
    sym = w.grow_diag_final_and(fwd, rev, n_src=4, n_trg=4)
    assert (3, 3) in sym


def test_freq_band_thresholds():
    assert w.freq_band(1) == "low"
    assert w.freq_band(4) == "low"
    assert w.freq_band(5) == "mid"
    assert w.freq_band(49) == "mid"
    assert w.freq_band(50) == "high"


def test_exclude_ii045_recorded():
    assert "II_045" in w.EXCLUDE_CHAPTERS
