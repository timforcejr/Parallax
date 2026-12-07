"""unit tests: subword span selection + layer pooling (no HF/torch needed).

Run: "$NLP_PYTHON" -m pytest src/tests/test_ctx_extract_quixote.py -q
(pure-python / numpy logic only; the extraction pipeline itself needs NLPctx).
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ctx_extract_quixote import pool_layers, subword_span  # noqa: E402


def test_subword_span_single_subword():
    # "En un lugar" -> one subword token exactly covers "un" [3,5)
    offsets = [(0, 0), (0, 2), (3, 5), (6, 11), (0, 0)]
    special = [1, 0, 0, 0, 1]
    idx = subword_span(offsets, special, 3, 5)
    assert idx == [2]


def test_subword_span_multi_subword_word_split_right():
    # "Mancha" split into "Man" [18,21) + "cha" [21,24); target word span [18,24)
    offsets = [(0, 0), (0, 2), (3, 5), (6, 11), (12, 14), (15, 17),
               (18, 21), (21, 24), (0, 0)]
    special = [1, 0, 0, 0, 0, 0, 0, 0, 1]
    idx = subword_span(offsets, special, 18, 24)
    assert idx == [6, 7]  # both pieces of the split word, nothing else


def test_subword_span_excludes_special_tokens():
    offsets = [(0, 0), (0, 3), (0, 0)]
    special = [1, 0, 1]
    # a pad/special slot that happens to share the (0,0) offset of CLS must not
    # be picked up even if its char span coincidentally overlaps
    idx = subword_span(offsets, special, 0, 3)
    assert idx == [1]


def test_subword_span_no_overlap_returns_empty():
    offsets = [(0, 0), (0, 2), (3, 5), (0, 0)]
    special = [1, 0, 0, 1]
    idx = subword_span(offsets, special, 10, 15)
    assert idx == []


def test_pool_layers_mean_over_subwords():
    # L=2 layers, seq_len=4, H=3
    hidden = np.zeros((2, 4, 3), dtype=np.float32)
    hidden[:, 1, :] = 1.0
    hidden[:, 2, :] = 3.0
    pooled = pool_layers(hidden, [1, 2])
    assert pooled.shape == (2, 3)
    assert np.allclose(pooled, 2.0)  # mean(1,3) = 2 per layer/dim


def test_pool_layers_single_subword_is_identity():
    hidden = np.arange(2 * 4 * 3, dtype=np.float32).reshape(2, 4, 3)
    pooled = pool_layers(hidden, [3])
    assert np.allclose(pooled, hidden[:, 3, :])


def test_pool_layers_empty_raises():
    hidden = np.zeros((2, 4, 3), dtype=np.float32)
    try:
        pool_layers(hidden, [])
        assert False, "expected ValueError"
    except ValueError:
        pass
