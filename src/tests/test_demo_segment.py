from itertools import islice
from pathlib import Path

import pytest

from demo_segment import segment
import preprocess_zh


def test_segment_parity_local_corpus():
    """Compare 200 local lines with direct NFKC/OpenCC/jieba calls.

    For the presegmented zhmod fallback, spaces are removed to reconstruct input;
    this checks implementation parity, not fidelity to the original raw corpus
    or accuracy of either tokenizer.
    """
    import unicodedata
    jieba = pytest.importorskip('jieba')
    opencc = pytest.importorskip('opencc')
    assert jieba.__version__ == '0.42.1'
    converter = opencc.OpenCC(preprocess_zh.OPENCC_CONFIG)
    root = Path(__file__).resolve().parents[2]
    candidates = list((root / 'data/clean').glob('*zhwiki*.txt'))
    if not candidates:
        candidates = [root / 'data/clean/zhmod.txt']
    path = next((p for p in candidates if p.is_file()), None)
    if path is None:
        pytest.skip('no local zhwiki or zhmod corpus available')
    with path.open(encoding='utf-8') as f:
        lines = list(islice((line.strip() for line in f if line.strip()), 200))
    if len(lines) < 200:
        pytest.skip('local corpus has fewer than 200 non-empty lines')
    for line in lines:
        if path.name == 'zhmod.txt':
            line = line.replace(' ', '')
        reference = jieba.lcut(converter.convert(unicodedata.normalize('NFKC', line)))
        assert segment(line) == ' '.join(reference).split()
