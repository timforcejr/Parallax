"""Devanagari tokenizer + `lines` format in src/preprocess.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from preprocess import iter_lines_as_docs, tokenize  # noqa: E402


def test_devanagari_keeps_matras_virama_nukta():
    toks = tokenize("हिन्दी भाषा क़लम। किताब ॥ 1987 ९९ Delhi दिल्ली‍", script="devanagari")
    assert toks == ["हिन्दी", "भाषा", "क़लम", "किताब", "दिल्ली"]


def test_nukta_precomposed_equals_decomposed():
    assert tokenize("क़", script="devanagari") == tokenize("क़", script="devanagari")


def test_latin_default_unchanged():
    assert tokenize("Año naïve 1998 foo_bar") == ["año", "naïve", "foo", "bar"]


def test_lines_drop_edges(tmp_path):
    f = tmp_path / "slice.txt"
    f.write_text("partial head\nline one\n\nline two\npartial tail", encoding="utf-8")
    assert [d.strip() for d in iter_lines_as_docs(f, drop_edges=True)] == ["line one", "line two"]
    assert len(list(iter_lines_as_docs(f))) == 4
