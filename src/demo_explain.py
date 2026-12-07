"""CPU LaBSE explanations: model preferences are not correctness judgments."""
import argparse
import hashlib
import json
import os
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
from paths import REPO_ROOT

ASSETS = REPO_ROOT / 'demo/site/assets'


def _word(s):
    return any(unicodedata.category(c)[0] in 'LMN' for c in s)


@lru_cache(maxsize=1)
def _model():
    os.environ['HF_HUB_OFFLINE'] = '1'
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer('sentence-transformers/LaBSE', cache_folder=str(REPO_ROOT / 'models/hf/cache/hub'), device='cpu', local_files_only=True)
    model.max_seq_length = 128
    return model.eval()


@lru_cache(maxsize=1)
def _assets():
    manifest = json.loads((ASSETS / 'assets.manifest.json').read_text())
    for name in ('zh.vocab.json', 'zh.neighbors.u32.bin', 'calibration.json'):
        if hashlib.sha256((ASSETS / name).read_bytes()).hexdigest() != manifest['files'][name]:
            raise ValueError('asset checksum mismatch: ' + name)
    vocab = json.loads((ASSETS / 'zh.vocab.json').read_text())
    n = manifest['vectors']['zh']['count']
    if len(vocab) != n or len(set(vocab)) != n:
        raise ValueError('invalid vocabulary')
    neighbors = np.fromfile(ASSETS / 'zh.neighbors.u32.bin', dtype='<u4')
    if neighbors.size != n * 10 or np.any(neighbors >= n):
        raise ValueError('invalid neighbors')
    calibration = json.loads((ASSETS / 'calibration.json').read_text())['zh']['good']
    if not calibration or not np.isfinite(calibration).all():
        raise ValueError('invalid calibration')
    return vocab, {w: i for i, w in enumerate(vocab)}, neighbors.reshape(n, 10), np.asarray(calibration)


def _links(model, en, zh, src, segs):
    import torch
    def word_vectors(text, spans):
        encoded = model.tokenizer(text, return_offsets_mapping=True, return_tensors='pt', truncation=False)
        offsets = encoded.pop('offset_mapping')[0].tolist()
        with torch.no_grad():
            h = model[0].auto_model(**encoded).last_hidden_state[0]
        vectors, ids = [], []
        for idx, (a, b) in enumerate(spans):
            pieces = [i for i, (x, y) in enumerate(offsets) if y > x and x < b and y > a]
            if pieces:
                vectors.append(h[pieces].mean(dim=0)); ids.append(idx)
        return vectors, ids
    sv, si = word_vectors(en, [(m.start(), m.end()) for m in src])
    pos = 0; spans = []
    for s in segs:
        spans.append((pos, pos + len(s))); pos += len(s)
    tv, ti = word_vectors(zh, spans)
    if not sv or not tv:
        return []
    s = torch.nn.functional.normalize(torch.stack(sv), dim=1)
    t = torch.nn.functional.normalize(torch.stack(tv), dim=1)
    sim = (s @ t.T).numpy(); a = sim.argmax(axis=1); b = sim.argmax(axis=0)
    return [{'source_index': si[i], 'target_index': ti[j]} for i, j in enumerate(a) if b[j] == i and _word(segs[ti[j]])]


SCHEMA_VERSION = 2
MODEL_ID = 'sentence-transformers/LaBSE'
MAX_CHARS = 1000          # cheap pre-tokeniser cap; the binding limit stays 128 LaBSE tokens
MAX_SEGMENTS = 256
_EN_TOKEN = re.compile(r"[A-Za-z0-9]+(?:[\u2019'][A-Za-z]+)?")   # pre-registered ASCII tokeniser
_HAN = re.compile('[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff\U00020000-\U0003134f]')
# pairs. zh is unchanged (segments from demo_segment); es/hi are segmented here into word runs (Unicode
# categories L/M/N, so Devanagari matras and virama stay inside the word) and the gaps between them, so that
# ''.join(segments) == the normalised text. es: NFC, Latin letters required; hi: NFC + ZWJ/ZWNJ strip (the HImod
# training path, preprocess ), Devanagari required.
PAIRS = ('zh', 'es', 'hi')
PAIR_NAMES = {'zh': 'Chinese', 'es': 'Spanish', 'hi': 'Hindi'}
_LATIN = re.compile('[A-Za-z\u00c0-\u024f]')
_DEVA = re.compile('[\u0900-\u0963\u0971-\u097f]')
_SCRIPT_RE = {'es': _LATIN, 'hi': _DEVA}
_ZW = re.compile('[\u200b-\u200d\u2060\ufeff]')


class ExplainError(ValueError):
    """Input refusal with a stable code: empty, too_long, non_ascii_en, no_zh, no_es, no_hi, invalid_input."""
    def __init__(self, code, message):
        super().__init__(code + ': ' + message); self.code = code


def _wordchar(c):
    return unicodedata.category(c)[0] in 'LMN'


def normalise_target(text, pair):
    """es: NFC; hi: NFC after a ZWJ/ZWNJ strip (as the HImod corpus); zh is never passed here."""
    if pair == 'hi':
        text = _ZW.sub('', text)
    return unicodedata.normalize('NFC', text)


def segment(text, pair):
    """es/hi -> word runs and the gaps between them (joined they give the normalised text back)."""
    if pair not in ('es', 'hi'):
        raise ExplainError('invalid_input', 'segment() serves es and hi; zh uses demo_segment')
    if not isinstance(text, str):
        raise ExplainError('invalid_input', 'expected a string')
    text = normalise_target(text, pair)
    out = []
    for c in text:
        if out and _wordchar(c) == _wordchar(out[-1][-1]):
            out[-1] += c
        else:
            out.append(c)
    return out


def _limit(model, text):
    if len(model.tokenizer(text, truncation=False)['input_ids']) > 128:
        raise ExplainError('too_long', 'input exceeds 128 LaBSE tokens')


def _validate(en, zh_segs, word_index, zh_raw, pair='zh'):
    if pair not in PAIRS:
        raise ExplainError('invalid_input', 'pair must be zh, es or hi')
    if not isinstance(en, str) or not isinstance(zh_segs, list) or not all(isinstance(s, str) for s in zh_segs):
        raise ExplainError('invalid_input', 'expected an English string and a list of Chinese segment strings')
    if zh_raw is not None and not isinstance(zh_raw, str):
        raise ExplainError('invalid_input', 'zh_raw must be a string when given')
    if not en.strip() or not zh_segs or not ''.join(zh_segs).strip():
        raise ExplainError('empty', 'expected nonempty English and Chinese segment strings')
    if not all(zh_segs):
        raise ExplainError('invalid_input', 'segments must be nonempty strings')
    if len(en) > MAX_CHARS or len(''.join(zh_segs)) > MAX_CHARS or len(zh_segs) > MAX_SEGMENTS or (zh_raw is not None and len(zh_raw) > MAX_CHARS):
        raise ExplainError('too_long', 'input exceeds %d characters or %d segments' % (MAX_CHARS, MAX_SEGMENTS))
    if any(ord(c) > 127 and unicodedata.category(c)[0] in 'LMN' for c in en):
        raise ExplainError('non_ascii_en', 'English tokeniser is ASCII-only; non-ASCII letters or digits found')
    if pair == 'zh' and not _HAN.search(''.join(zh_segs)):
        raise ExplainError('no_zh', 'no Chinese (Han) character in the segments')
    if pair != 'zh' and not _SCRIPT_RE[pair].search(''.join(zh_segs)):
        raise ExplainError('no_' + pair, 'no %s-script letter in the segments' % ('Latin' if pair == 'es' else 'Devanagari'))
    if word_index is not None:
        if isinstance(word_index, bool) or not isinstance(word_index, int) or not 0 <= word_index < len(zh_segs) or not _word(zh_segs[word_index]):
            raise ExplainError('invalid_input', 'word_index must index a word segment')


def _revision():
    ref = REPO_ROOT / 'models/hf/cache/hub/models--sentence-transformers--LaBSE/refs/main'
    return ref.read_text().strip()


@lru_cache(maxsize=1)
def _calibration_hi():
    _assets()                                        # verifies the calibration.json checksum first
    cal = json.loads((ASSETS / 'calibration.json').read_text())['hi']['good']
    if not cal or not np.isfinite(cal).all():
        raise ValueError('invalid calibration')
    return np.asarray(cal)


def explain(en, zh_segs, word_index=None, zh_raw=None, pair='zh'):
    """Occlusion gains, swaps and links for one pair. word_index selects the swap word (default: highest gain).
    pair='zh' (default) is the path, byte-identical; 'es'/'hi' take segments from segment()."""
    _validate(en, zh_segs, word_index, zh_raw, pair)
    if pair != 'zh':
        return _explain_other(en, zh_segs, word_index, zh_raw, pair)
    model = _model(); zh = ''.join(zh_segs)
    _limit(model, en); _limit(model, zh)
    vocab, lookup, neighbors, cal = _assets()
    src = list(_EN_TOKEN.finditer(en))
    target_indices = [i for i, s in enumerate(zh_segs) if _word(s)]
    occlude_src = len(src) >= 2; occlude_tgt = len(target_indices) >= 2   # never compare against an emptied side
    deletions = ([en[:m.start()] + en[m.end():] for m in src] if occlude_src else []) + ([''.join(zh_segs[:i] + zh_segs[i+1:]) for i in target_indices] if occlude_tgt else [])
    texts = [en, zh] + deletions
    for text in texts[2:]: _limit(model, text)
    embeddings = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    score = float(embeddings[0] @ embeddings[1])
    ns = len(src) if occlude_src else 0
    sg = [{'word': m.group(), 'gain': float(embeddings[2+i] @ embeddings[1] - score)} for i, m in enumerate(src)] if occlude_src else []
    tg = [{'index': j, 'word': zh_segs[j], 'gain': float(embeddings[2+ns+i] @ embeddings[0] - score)} for i, j in enumerate(target_indices)] if occlude_tgt else []
    best = max(tg, key=lambda x: x['gain']) if tg else None
    top_index = best['index'] if best is not None and best['gain'] > 0 else None
    target_state = 'too_short_to_occlude' if not occlude_tgt else ('ok' if top_index is not None else 'no_word_stands_out')
    source_state = 'ok' if occlude_src else 'too_short_to_occlude'
    if word_index is not None:
        swap_index, basis = word_index, 'clicked'
    elif best is not None:
        swap_index, basis = best['index'], 'highest_gain'   # default stays the top-gain word, also when its gain <= 0 (not a Top-1)
    else:
        swap_index, basis = None, 'none'
    swaps = []; swap_state = 'none' if swap_index is None else 'not_in_vocabulary'
    if swap_index is not None and zh_segs[swap_index] in lookup:
        candidates = [vocab[int(i)] for i in neighbors[lookup[zh_segs[swap_index]], :5]]
        variants = [''.join(zh_segs[:swap_index] + [w] + zh_segs[swap_index+1:]) for w in candidates]
        for variant in variants: _limit(model, variant)
        ve = model.encode(variants, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
        swaps = [{'word': w, 'delta_cos': float(v @ embeddings[0] - score)} for w, v in zip(candidates, ve)]
        swap_state = 'ok'
    state = 'too_short_to_occlude' if 'too_short_to_occlude' in (source_state, target_state) else target_state
    return {'schema_version': SCHEMA_VERSION, 'state': state,
            'input': {'en': en, 'zh_raw': zh_raw, 'zh_segments': list(zh_segs), 'word_index': word_index},
            'normalised': {'en': en, 'zh': zh, 'note': 'zh segments come from demo_segment (NFKC, OpenCC t2s, jieba); en is used as given'},
            'model': {'id': MODEL_ID, 'revision': _revision(), 'max_tokens': 128},
            'score': {'cosine': score, 'percentile': float(100 * np.mean(cal <= score)), 'label': 'Bible pairs, possibly seen in training'},
            'source': {'label': 'unvalidated', 'state': source_state, 'gains': sg},
            'target': {'state': target_state, 'gains': tg, 'top_index': top_index},
            'swaps': {'label': 'model preference, not correctness; unvalidated', 'state': swap_state, 'basis': basis, 'word_index': swap_index, 'candidates': swaps},
            'links': {'label': 'display only', 'pairs': _links(model, en, zh, src, zh_segs)},
            'note': 'out of domain for free text: validated only on synthetic single-word corruptions of Bible verses (zh); on 9 author-written pairs the intended word was top-1 in 3'}


def _explain_other(en, segs, word_index, raw, pair):
    """es/hi: occlusion gains and links as for zh; no swaps (no screened neighbour assets for these pairs);
    percentile only where calibration.json has the pair (hi yes, es no). All word highlights are unvalidated."""
    model = _model(); tgt = ''.join(segs)
    _limit(model, en); _limit(model, tgt)
    _assets()
    src = list(_EN_TOKEN.finditer(en))
    target_indices = [i for i, s in enumerate(segs) if _word(s)]
    occlude_src = len(src) >= 2; occlude_tgt = len(target_indices) >= 2
    deletions = ([en[:m.start()] + en[m.end():] for m in src] if occlude_src else []) + ([''.join(segs[:i] + segs[i+1:]) for i in target_indices] if occlude_tgt else [])
    texts = [en, tgt] + deletions
    for text in texts[2:]: _limit(model, text)
    embeddings = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    score = float(embeddings[0] @ embeddings[1])
    ns = len(src) if occlude_src else 0
    sg = [{'word': m.group(), 'gain': float(embeddings[2+i] @ embeddings[1] - score)} for i, m in enumerate(src)] if occlude_src else []
    tg = [{'index': j, 'word': segs[j], 'gain': float(embeddings[2+ns+i] @ embeddings[0] - score)} for i, j in enumerate(target_indices)] if occlude_tgt else []
    best = max(tg, key=lambda x: x['gain']) if tg else None
    top_index = best['index'] if best is not None and best['gain'] > 0 else None
    target_state = 'too_short_to_occlude' if not occlude_tgt else ('ok' if top_index is not None else 'no_word_stands_out')
    source_state = 'ok' if occlude_src else 'too_short_to_occlude'
    state = 'too_short_to_occlude' if 'too_short_to_occlude' in (source_state, target_state) else target_state
    if pair == 'hi':
        cal = _calibration_hi()
        score_out = {'cosine': score, 'percentile': float(100 * np.mean(cal <= score)), 'label': 'Bible pairs (hi-IRV), possibly seen in training'}
    else:
        score_out = {'cosine': score, 'percentile': None, 'label': 'no calibration for this pair'}
    return {'schema_version': SCHEMA_VERSION, 'pair': pair, 'state': state,
            'input': {'en': en, 'pair': pair, 'tgt_raw': raw, 'tgt_segments': list(segs), 'word_index': word_index},
            'normalised': {'en': en, 'tgt': tgt, 'note': '%s: NFC%s, split into Unicode letter/mark/digit runs; en is used as given' % (pair, ' after a ZWJ/ZWNJ strip' if pair == 'hi' else '')},
            'model': {'id': MODEL_ID, 'revision': _revision(), 'max_tokens': 128},
            'score': score_out,
            'source': {'label': 'unvalidated', 'state': source_state, 'gains': sg},
            'target': {'label': 'unvalidated', 'state': target_state, 'gains': tg, 'top_index': top_index},
            'swaps': {'label': 'not available for this pair', 'state': 'not_available', 'basis': 'none', 'word_index': None, 'candidates': []},
            'links': {'label': 'display only', 'pairs': _links(model, en, tgt, src, segs)},
            'note': 'unvalidated for this pair: the word-highlight validation (synthetic single-word corruptions of Bible verses) covers zh only'}


WITHHELD = '[withheld]'      # the placeholder shown where a screened token, segment or character was withheld


def _overlaps(a, b, spans):
    return any(a < y and x < b for x, y in spans)


def withheld_sources(en, spans):
    """indices (in _EN_TOKEN order) of English tokens whose character span overlaps a whole-sentence screen hit."""
    return {i for i, m in enumerate(_EN_TOKEN.finditer(en)) if _overlaps(m.start(), m.end(), spans)} if spans else set()


def withheld_segments(segs, spans):
    """indices of target segments whose character span (in ''.join(segs)) overlaps a whole-sentence screen hit."""
    out, pos = set(), 0
    for k, s in enumerate(segs):
        if spans and _overlaps(pos, pos + len(s), spans):
            out.add(k)
        pos += len(s)
    return out


def mask_en(en, spans):
    """`en` with every hit span, widened to the English tokens it touches, replaced by the placeholder."""
    iv = sorted([(a, b) for a, b in spans] + [(m.start(), m.end()) for m in _EN_TOKEN.finditer(en) if _overlaps(m.start(), m.end(), spans)])
    merged = []
    for a, b in iv:
        if merged and a < merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    for a, b in reversed(merged):
        en = en[:a] + WITHHELD + en[b:]
    return en


def _shift(i, removed):
    return i - sum(1 for w in removed if w < i)


def withhold(res, en, segs, en_spans, tgt_spans):
    """apply the whole-sentence screen to an explain() result (all pairs; callers skip it when there is no hit, so
    non-screened output is untouched). Every English token / target segment overlapping a hit span is dropped from the
    gains, links and swap word, and the echoed texts carry the placeholder instead. Numbers of the remaining rows are
    unchanged; only counts of withheld items are added (res['withheld'])."""
    zh = res.get('pair', 'zh') == 'zh'; k = 'zh' if zh else 'tgt'
    ws, wt = withheld_sources(en, en_spans), withheld_segments(segs, tgt_spans)
    msegs = [WITHHELD if i in wt else x for i, x in enumerate(segs)]
    inp, nrm = res['input'], res['normalised']
    if en_spans:
        inp['en'] = nrm['en'] = mask_en(en, en_spans)
    if tgt_spans:
        inp[k + '_raw'] = nrm[k] = ''.join(msegs); inp[k + '_segments'] = msegs
    if ws:
        res['source']['gains'] = [g for i, g in enumerate(res['source']['gains']) if i not in ws]
        res['source']['state'] = 'ok' if len(res['source']['gains']) >= 2 else 'too_short_to_occlude'
    if wt:
        tg = [g for g in res['target']['gains'] if g['index'] not in wt]
        best = max(tg, key=lambda x: x['gain']) if tg else None
        top = best['index'] if best is not None and best['gain'] > 0 else None
        res['target'].update(gains=tg, top_index=top, state='too_short_to_occlude' if len(tg) < 2 else ('ok' if top is not None else 'no_word_stands_out'))
        sw = res.get('swaps')
        if isinstance(sw, dict) and sw.get('word_index') in wt:
            sw.update(candidates=[], state='withheld', basis='withheld', word_index=None)
    if ws or wt:
        res['state'] = 'too_short_to_occlude' if 'too_short_to_occlude' in (res['source']['state'], res['target']['state']) else res['target']['state']
        res['links']['pairs'] = [{**p, 'source_index': _shift(p['source_index'], ws)} for p in res['links']['pairs']
                                 if p['source_index'] not in ws and p['target_index'] not in wt]
    res['withheld'] = {'source': len(ws), 'target': len(wt)}
    return res


CHARS_LABEL = 'unvalidated (character view; validation was word-level)'


def _split_units(model, zh, segs):
    """split each Han-only multi-character word segment into single characters unless the LaBSE tokenizer merges
    characters of that word into one piece (then the word stays one unit: no invented per-character split).
    -> units (''.join(units) == zh), parent segment index per unit, indices of unsplit multi-char (merged) units."""
    offsets = [(a, b) for a, b in model.tokenizer(zh, return_offsets_mapping=True, truncation=False)['offset_mapping'] if b > a]
    units, parent, merged, pos = [], [], set(), 0
    for k, s in enumerate(segs):
        a, b = pos, pos + len(s); pos = b
        if len(s) > 1 and all(_HAN.match(c) for c in s):
            if any(y - x > 1 and x < b and y > a for x, y in offsets):
                merged.add(len(units)); units.append(s); parent.append(k)
            else:
                for c in s:
                    units.append(c); parent.append(k)
        else:
            units.append(s); parent.append(k)
    return units, parent, merged


def explain_chars(en, zh_segs, screen_fn, en_spans=(), tgt_spans=()):
    """display-only zh character view: per-character occlusion gains (LaBSE) and character links for the same
    word segments the word view uses. screen_fn(list[str]) -> list[bool] is the committed zh screen: each word is
    screened first and its characters render only if the word (and each of its characters) passes. No percentile,
    no swaps, no neighbours; explain() is untouched. en_spans / tgt_spans are the whole-sentence screen hit spans;
    every target segment or English token overlapping one is withheld here too (placeholder, no ribbon, no link)."""
    _validate(en, zh_segs, None, None, 'zh')
    model = _model(); zh = ''.join(zh_segs)
    _limit(model, en); _limit(model, zh)
    _assets()
    words = [k for k, s in enumerate(zh_segs) if _word(s)]
    flags = screen_fn([zh_segs[k] for k in words])
    if not isinstance(flags, list) or len(flags) != len(words):
        raise ValueError('screen reply')
    blocked = {k for k, f in zip(words, flags) if f}
    wt, ws = withheld_segments(zh_segs, tgt_spans), withheld_sources(en, en_spans)
    blocked |= {k for k in wt if _word(zh_segs[k])}
    units, parent, merged = _split_units(model, zh, zh_segs)
    chars = sorted({u for u, p in zip(units, parent) if p not in blocked and _word(u)})
    cflags = screen_fn(chars)
    if not isinstance(cflags, list) or len(cflags) != len(chars):
        raise ValueError('screen reply')
    hit = {c for c, f in zip(chars, cflags) if f}
    blocked |= {p for u, p in zip(units, parent) if u in hit}          # a screened character withholds its whole word
    keep = [i for i, (u, p) in enumerate(zip(units, parent)) if _word(u) and p not in blocked]
    occlude = len(keep) >= 2                                             # never compare against an emptied side
    texts = [en, zh] + ([''.join(units[:i] + units[i+1:]) for i in keep] if occlude else [])
    emb = model.encode(texts, batch_size=128, normalize_embeddings=True, show_progress_bar=False)
    score = float(emb[0] @ emb[1])
    gains = [{'index': i, 'word': units[i], 'seg': parent[i], 'merged': i in merged, 'gain': float(emb[2+n] @ emb[0] - score)} for n, i in enumerate(keep)] if occlude else []
    best = max(gains, key=lambda x: x['gain']) if gains else None
    top = best['index'] if best is not None and best['gain'] > 0 else None
    state = 'too_short_to_occlude' if not occlude else ('ok' if top is not None else 'no_word_stands_out')
    shown = set(keep)
    links = [{**p, 'source_index': _shift(p['source_index'], ws)} for p in _links(model, en, zh, list(_EN_TOKEN.finditer(en)), units)
             if p['target_index'] in shown and p['source_index'] not in ws]
    return {'schema_version': SCHEMA_VERSION, 'view': 'characters', 'label': CHARS_LABEL, 'word_segments': [WITHHELD if k in wt else x for k, x in enumerate(zh_segs)],
            'target': {'state': state, 'gains': gains, 'top_index': top},
            'links': {'label': 'display only', 'pairs': links if occlude else []},
            'withheld_words': len(blocked), 'merged_units': len(merged & shown)}


def main():
    p = argparse.ArgumentParser(); p.add_argument('--en', required=True); p.add_argument('--input', required=True); p.add_argument('--output', required=True); p.add_argument('--with-crosslingual', action='store_true'); p.add_argument('--word-index', type=int, default=None)
    a = p.parse_args()
    if a.with_crosslingual: p.error('cross-lingual neighbours are unavailable')
    try:
        data = json.loads(Path(a.input).read_text(encoding='utf-8'))
        if isinstance(data, list) and len(data) == 1 and isinstance(data[0], list): data = data[0]
        result = explain(a.en, data, word_index=a.word_index)
        Path(a.output).write_text(json.dumps(result, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n', encoding='utf-8')
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(json.dumps({'error': str(exc), 'code': getattr(exc, 'code', 'invalid_input')}, ensure_ascii=True), file=sys.stderr); return 1


if __name__ == '__main__': sys.exit(main())
