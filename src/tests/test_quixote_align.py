"""tests: Gutenberg/chapter splitting, sentence splitter, G-C1 sample freezer.

Pure-python parts of src/quixote_align.py only (no torch/vecalign), so they run
under the default `NLP` pytest.
"""
import csv
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import quixote_align as q  # noqa: E402

ES_TOY = """header junk
*** START OF THE PROJECT GUTENBERG EBOOK DON QUIJOTE ***
Tasa
Prólogo del autor.

Primera parte del ingenioso hidalgo don Quijote de la Mancha

Capítulo primero. Que trata de la condición
del famoso hidalgo

En un lugar de la Mancha vivía un hidalgo. Tenía un rocín.

Segunda parte del ingenioso hidalgo don Quijote de la Mancha

Capítulo II. De la salida

— ¿Quién duda? —dijo él—. Salió de casa.

Finis

Segunda parte del ingenioso caballero don Quijote de la Mancha

TASA
Aprobación que no es capítulo.

Capítulo Primero. De lo que pasó

Cuenta Cide Hamete esto. Fin del cuento.

Fin
*** END OF THE PROJECT GUTENBERG EBOOK DON QUIJOTE ***
footer
"""

EN_TOY = """*** START OF THE PROJECT GUTENBERG EBOOK DON QUIXOTE ***
CONTENTS
CHAPTER I WHICH TREATS (toc line, not a heading)
DEDICATION OF PART I

To the Duke.

CHAPTER I.
WHICH TREATS OF THE CHARACTER
OF DON QUIXOTE

p007.jpg (150K)

Full Size

In a village of La Mancha there lived a gentleman. He had a hack.

CHAPTER II.
OF THE FIRST SALLY

“Who doubts it?” said he. He left home.

Volume II

DEDICATION OF VOLUME II.

To the Count.

THE AUTHOR’S PREFACE

Preface text.

CHAPTER I.
OF THE INTERVIEW

Cide Hamete relates this. End of tale.
*** END OF THE PROJECT GUTENBERG EBOOK DON QUIXOTE ***
"""


def _chs(text, lang):
    return q.split_chapters(q.strip_gutenberg(text), lang)


def test_strip_gutenberg_requires_markers():
    with pytest.raises(ValueError):
        q.strip_gutenberg("no markers here")
    body = q.strip_gutenberg(ES_TOY)
    assert "header junk" not in body and "footer" not in body


def test_roman():
    assert [q.roman_to_int(x) for x in ("I", "IV", "IX", "XLIX", "LII", "LXXIV", "primero")] == [1, 4, 9, 49, 52, 74, 1]


def test_es_chapter_split_parts_and_front_matter():
    chs = _chs(ES_TOY, "es")
    assert [c.key for c in chs] == ["I_001", "I_002", "II_001"]
    assert chs[0].title == "Que trata de la condición del famoso hidalgo"
    body = " ".join(p for c in chs for p in c.paragraphs)
    for junk in ("Tasa", "TASA", "Prólogo", "Aprobación", "Finis", "parte del ingenioso"):
        assert junk not in body, junk
    assert chs[2].paragraphs == ["Cuenta Cide Hamete esto. Fin del cuento."]


def test_en_chapter_split_images_titles_volume2():
    chs = _chs(EN_TOY, "en")
    assert [c.key for c in chs] == ["I_001", "I_002", "II_001"]
    assert chs[0].title == "WHICH TREATS OF THE CHARACTER OF DON QUIXOTE"
    assert chs[0].paragraphs == ["In a village of La Mancha there lived a gentleman. He had a hack."]
    body = " ".join(p for c in chs for p in c.paragraphs)
    for junk in ("jpg", "Full Size", "Volume II", "DEDICATION", "Preface text", "To the Count"):
        assert junk not in body, junk


def test_check_chapters_flags_mismatch():
    es, en = _chs(ES_TOY, "es"), _chs(EN_TOY, "en")
    probs = q.check_chapters(es, en)  # toy has 2+1, not 52+74
    assert any("Part I" in p for p in probs)
    assert not any("differ" in p for p in probs)
    assert "chapter keys differ between es and en" in q.check_chapters(es, en[:-1])


def test_dev_split_is_odd_part_one():
    assert q.Chapter("I", 3, "").is_dev and not q.Chapter("I", 4, "").is_dev
    assert not q.Chapter("II", 3, "").is_dev


@pytest.mark.parametrize("lang,text,expected", [
    ("es", "— ¿Quién duda? —dijo él—. Salió de casa.", ["— ¿Quién duda? —dijo él—.", "Salió de casa."]),
    ("es", "Llegó el Sr. Pérez con D. Quijote. Luego se fue.", ["Llegó el Sr. Pérez con D. Quijote.", "Luego se fue."]),
    ("es", "Dijo: «Vete». — Sí —respondió.", ["Dijo: «Vete».", "— Sí —respondió."]),
    ("es", "¡Válame Dios! ¿Qué es esto?", ["¡Válame Dios!", "¿Qué es esto?"]),
    ("en", "“Who doubts it?” said he. He left.", ["“Who doubts it?” said he.", "He left."]),
    ("en", "Mr. Smith came. “Go!” he said.", ["Mr. Smith came.", "“Go!” he said."]),
    ("en", "I have caught you! hand it over.", ["I have caught you! hand it over."]),
    ("en", "_Forse altro_ canterà.", ["Forse altro canterà."]),
])
def test_sentence_splitter(lang, text, expected):
    assert q.split_sentences(text, lang) == expected


def _pairs():
    pairs = []
    for part, nch in (("I", 6), ("II", 6)):
        for c in range(1, nch + 1):
            for i in range(20):
                es_ids = str(i) if i % 5 else f"{i},{i + 100}"
                en_ids = "" if i == 19 else str(i)
                pairs.append({"part": part, "chapter": f"{part}_{c:03d}", "is_dev": part == "I" and c % 2 == 1,
                              "es_ids": es_ids, "en_ids": en_ids, "es_text": f"es{i}", "en_text": f"en{i}",
                              "cost": "0.1"})
    return pairs


def test_allocate_sums_and_floor():
    alloc = q.allocate({"a": 500, "b": 3, "c": 50}, 100, 2)
    assert sum(alloc.values()) == 100 and alloc["b"] >= 2 and alloc["a"] > alloc["c"]


def test_build_sample_test_only_deterministic_stratified():
    rows, meta = q.build_sample(_pairs(), n=30, seed=7)
    rows2, _ = q.build_sample(_pairs(), n=30, seed=7)
    assert [r["id"] for r in rows] == [f"GC1-{i:03d}" for i in range(1, 31)]
    assert [(r["chapter"], r["_es_ids"]) for r in rows] == [(r["chapter"], r["_es_ids"]) for r in rows2]
    dev = {f"I_{c:03d}" for c in (1, 3, 5)}
    assert not any(r["chapter"] in dev for r in rows)  # dev chapters never sampled
    assert not any(r["alignment_type"].startswith("0") or r["alignment_type"].endswith("-0") for r in rows)
    assert {r["_part"] for r in rows} == {"I", "II"}
    assert {r["alignment_type"] for r in rows} == {"1-1", "2-1"}
    assert sum(meta["allocation"].values()) == 30


def test_freeze_sample_hash_readonly_and_no_overwrite(tmp_path):
    rows, _ = q.build_sample(_pairs(), n=10, seed=1)
    sheet, key = tmp_path / "s.csv", tmp_path / "k.csv"
    sha = q.freeze_sample(rows, sheet, key)
    assert sha == q.sha256_file(sheet) and len(sha) == 64
    assert not os.access(sheet, os.W_OK) or os.geteuid() == 0
    with open(sheet, encoding="utf-8") as f:
        r = list(csv.DictReader(f))
    assert list(r[0].keys()) == q.SHEET_COLS and all(x["judgment"] == "" and x["notes"] == "" for x in r)
    with pytest.raises(FileExistsError):
        q.freeze_sample(rows, sheet, key)


@pytest.mark.skipif(not (q.ES_RAW.exists() and q.EN_RAW.exists()
                          and q.ES_RAW.stat().st_size > 0 and q.EN_RAW.stat().st_size > 0), reason="raw Quixote texts not on disk")
def test_real_texts_have_52_plus_74_matching_chapters():
    es = q.split_chapters(q.strip_gutenberg(q.ES_RAW.read_text(encoding="utf-8")), "es")
    en = q.split_chapters(q.strip_gutenberg(q.EN_RAW.read_text(encoding="utf-8")), "en")
    assert q.check_chapters(es, en) == []
    assert len(es) == len(en) == 126
