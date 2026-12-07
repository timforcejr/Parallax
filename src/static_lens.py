"""static word lens (NLP env): nearest neighbours of one word in ENmod/ZHmod.

fastText skip-gram (word2vec family) vectors, monolingual lookup only: this shows
nearby usage as one model sees it, with no quality figure. Pool = full model
vocabulary. OOV words return `not_in_vocabulary` (the saved .kv has no n-gram
table, so no subword vector is ever synthesised). Never import measure.py or
align.py here: they shell out to git at import (provstamp.py:35-37).

    neighbours('river', 'en', k=10) -> dict

lang in en|zh|es|hi. Memory: EN plus ONE foreign space stay resident (switching es -> hi drops es).
"""
from __future__ import annotations

import gc
import hashlib
import json
import re
import unicodedata
from functools import lru_cache

import numpy as np

from paths import REPO_ROOT
import preprocess_zh as _pz            # zh conversion config (OpenCC t2s), 
from preprocess_zh import _pp          # training tokeniser (lowercase + TOKEN_RE)

SCHEMA_VERSION = 1
MAX_K = 50
MAX_WORD_CHARS = 30                    # preprocess max_token_len for both corpora
PANEL_LABEL = 'fastText skip-gram (word2vec family), ENmod/ZHmod'
SCREEN_PATH = REPO_ROOT / 'src/static_lens_screen.json'
SCREEN_SHA256 = '3fe72d047b3f5b71b6d259db94f71e635110b80423009610ba270dab736c75c8'
_LATIN_JUNK = re.compile(r'^[A-Za-z0-9_]+$')

# sha256 of the sidecar files as trained (models/{era/enmod,zh/zhmod}/full.meta.json).
MODELS = {
    'en': {'cell': 'ENmod', 'kv': 'models/era/enmod/full.kv',
           'kv_sha256': 'b233b4c44685006e5886f0d170f016a5bf8b2298d03fae897e9eb10cc1533bb8',
           'vectors_sha256': '941341590a44d8cba3e5925adf2b788b3963318f2e774fc695b4e0032651dbe2',
           'n': 299051, 'dim': 300},
    'zh': {'cell': 'ZHmod', 'kv': 'models/zh/zhmod/full.kv',
           'kv_sha256': 'df8f6fc9be94590ce0a3e66337f599b05aba47014d86d2a4b92fd4b092d0c590',
           'vectors_sha256': 'a02eb51a4e70516510f96d580fd41f588710fd206437d2543a6ffe78e080ccd3',
           'n': 298085, 'dim': 300},
    # eswiki / hiwiki + IndicCorp V2 skip-gram cells (models/{era/esmod,hi/himod}/full.meta.json), sha256 2026-11-13.
    # the es panel uses pretrained cc.es.300 top-50k (deduped, 40,478 keys) so neighbours and the
    # ES 3D view share one space; ESmod (eswiki skip-gram) stays pinned for RESULTS only.
    'es': {'cell': 'cc.es.300', 'kv': 'models/es/cc_es300_top50k.kv',
           'kv_sha256': '4c9f3101844e23aae27d770f5799170be403203fb0d7fe16c0c3c2e6778783e3',
           'vectors_sha256': '9b915216b42c2b468077552d13a86c2529331d9a7941090dc81e19ba236205f7',
           'n': 40478, 'dim': 300, 'label': 'pretrained Facebook fastText vectors (CC BY-SA 3.0), cc.es.300 top-50k',
           'pool': 'top-50k rows of cc.es.300', 'script': 'latin'},
    'hi': {'cell': 'HImod', 'kv': 'models/hi/himod/full.kv',
           'kv_sha256': 'a4a9c3337c204c33f2c305748105c1d7c3f39fd2c09d0d6d3ea338ff418f6deb',
           'vectors_sha256': 'bc097296b3c88686142d8635fb36e1770754875d74fbb75f6e8acab56d14ec9f',
           'n': 297313, 'dim': 300, 'label': 'fastText skip-gram (word2vec family), HImod', 'script': 'devanagari'},
}


class LensError(ValueError):
    """Input refusal with a stable code: invalid_input, empty, too_long, not_single_token."""
    def __init__(self, code, message):
        super().__init__(code + ': ' + message); self.code = code


def _sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 24), b''):
            h.update(block)
    return h.hexdigest()


@lru_cache(maxsize=1)
def _screen():
    """-> {'en': frozenset, 'es': frozenset, 'zh': tuple, 'hi': tuple}; any missing/empty list fails closed."""
    if _sha256(SCREEN_PATH) != SCREEN_SHA256:
        raise ValueError('screen list checksum mismatch: ' + str(SCREEN_PATH))
    d = json.loads(SCREEN_PATH.read_text(encoding='utf-8'))
    out = {}
    for lang in ('en', 'es', 'zh', 'hi'):
        v = d.get(lang)
        if not (isinstance(v, list) and v and all(isinstance(x, str) and x for x in v)):
            raise ValueError('invalid screen list: ' + lang)
        out[lang] = frozenset(x.lower() for x in v) if lang in _TOKEN_LANGS else tuple(v)
    return out


_TOKEN_LANGS = ('en', 'es')           # exact token (or token minus plural -s/-es); zh/hi are substring
_TOKEN_RE = re.compile(r'[^\W\d_]+')


def _tok_hit(tok, terms):
    return tok in terms or (tok.endswith('s') and tok[:-1] in terms) or (tok.endswith('es') and tok[:-2] in terms)


def screened(word: str, lang: str, extra=()) -> bool:
    """True if `word` (one displayed word) hits the committed screen for `lang` (en|es|zh|hi). Unknown lang fails closed."""
    sc = _screen()
    if lang in _TOKEN_LANGS:
        return _tok_hit(word.lower(), sc[lang] | frozenset(extra))
    if lang in sc:
        return any(t in word for t in sc[lang] + tuple(extra))
    raise ValueError('unknown screen language: ' + repr(lang))


def screened_text(text: str, lang: str) -> bool:
    """True if any token (en/es) or substring (zh/hi) of free text hits the screen, e.g. MT output."""
    sc = _screen()
    if lang in _TOKEN_LANGS:
        return any(_tok_hit(t, sc[lang]) for t in _TOKEN_RE.findall(text.lower()))
    if lang in sc:
        return any(t in text for t in sc[lang])
    raise ValueError('unknown screen language: ' + repr(lang))


def screen_spans(text: str, lang: str) -> list:
    """[[start, end], ...] character spans (merged, sorted) of every screen hit in `text`; [] iff not screened_text.
    en/es: the matching letter-run tokens; zh/hi: every occurrence of every term (overlapping ones merge). Fails closed:
    a hit with no locatable span (e.g. lower() changed the token run) withholds the whole text."""
    sc = _screen()
    if lang not in sc:
        raise ValueError('unknown screen language: ' + repr(lang))
    raw = []
    if lang in _TOKEN_LANGS:
        raw = [m.span() for m in _TOKEN_RE.finditer(text) if _tok_hit(m.group().lower(), sc[lang])]
    else:
        for t in sc[lang]:
            i = text.find(t)
            while i != -1:
                raw.append((i, i + len(t))); i = text.find(t, i + 1)
    if not raw:
        return [[0, len(text)]] if screened_text(text, lang) else []
    out = []
    for a, b in sorted(raw):
        if out and a <= out[-1][1]:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


_RESIDENT = {}


def _load(lang):
    """EN plus at most one foreign space resident; loading another foreign space drops the old one."""
    if lang not in _RESIDENT:
        if lang != 'en':
            for other in [k for k in _RESIDENT if k != 'en']:
                del _RESIDENT[other]
            gc.collect()
        _RESIDENT[lang] = _load_uncached(lang)
    return _RESIDENT[lang]


_load.cache_clear = _RESIDENT.clear


def _load_uncached(lang):
    from gensim.models import KeyedVectors
    spec = MODELS[lang]
    kv_path = REPO_ROOT / spec['kv']
    vec_path = kv_path.with_name(kv_path.name + '.vectors.npy')
    for path, want in ((kv_path, spec['kv_sha256']), (vec_path, spec['vectors_sha256'])):
        if _sha256(path) != want:
            raise ValueError('model checksum mismatch: ' + spec['kv'])
    kv = KeyedVectors.load(str(kv_path), mmap='r')
    if type(kv) is not KeyedVectors or kv.vectors.shape != (spec['n'], spec['dim']) or len(kv.index_to_key) != spec['n']:
        raise ValueError('unexpected model layout: ' + spec['kv'])
    norms = np.linalg.norm(kv.vectors, axis=1)
    if not np.all(np.isfinite(norms)) or np.any(norms == 0):
        raise ValueError('nonfinite or zero vectors: ' + spec['kv'])
    return kv, norms


@lru_cache(maxsize=1)
def _t2s():
    import opencc
    conv = opencc.OpenCC(_pz.OPENCC_CONFIG)
    conv.convert('x')
    return conv


def normalise(word: str, lang: str) -> str:
    """Training-time normalisation: en lowercase; zh NFKC + OpenCC t2s, then the
    shared tokeniser (lowercase, letter runs) that both corpora went through."""
    if lang == 'zh':
        word = _t2s().convert(unicodedata.normalize('NFKC', word))
    script = MODELS.get(lang, {}).get('script', 'latin')
    if script == 'devanagari':                       # the HImod training path: NFC + ZWJ/ZWNJ strip
        word = unicodedata.normalize('NFC', _pp._ZW_RE.sub('', word))
    word = word.strip()
    toks = _pp.tokenize(word, min_len=1, max_len=MAX_WORD_CHARS, lower=True, script=script)
    if len(toks) != 1 or toks[0] != word.lower():
        raise LensError('not_single_token', 'input is not one token under the training tokeniser')
    return toks[0]


def _validate(word, lang, k):
    if not isinstance(word, str) or not isinstance(lang, str) or isinstance(k, bool) or not isinstance(k, int):
        raise LensError('invalid_input', 'expected word: str, lang: str, k: int')
    if lang not in MODELS:
        raise LensError('invalid_input', 'lang must be en, zh, es or hi')
    if not 1 <= k <= MAX_K:
        raise LensError('invalid_input', 'k must be in 1..%d' % MAX_K)
    if not word.strip():
        raise LensError('empty', 'empty word')
    if len(word) > MAX_WORD_CHARS:
        raise LensError('too_long', 'word exceeds %d characters' % MAX_WORD_CHARS)


def neighbours(word, lang, k=10, *, extra_screen=()):
    """Top-k cosine neighbours of `word` over the full vocabulary. `extra_screen`
    can only add screen terms (tests), never remove committed ones."""
    _validate(word, lang, k)
    if not isinstance(extra_screen, (tuple, list)) or not all(isinstance(x, str) and x for x in extra_screen):
        raise LensError('invalid_input', 'extra_screen must be a list of nonempty strings')
    norm = normalise(word, lang)
    spec = MODELS[lang]
    out = {'schema_version': SCHEMA_VERSION, 'input': {'word': word, 'lang': lang, 'k': k}, 'normalised': norm,
           'panel': {'label': spec.get('label', PANEL_LABEL), 'cell': spec['cell'], 'pool': spec.get('pool', 'full vocabulary'), 'pool_size': spec['n'],
                     'kv_sha256': spec['kv_sha256'], 'note': 'nearby usage as one model sees it; monolingual lookup, no quality figure'},
           'neighbours': [], 'dropped_latin': 0, 'dropped_screen': 0}
    if screened(norm, lang, extra_screen):
        return {**out, 'state': 'screened'}
    kv, norms = _load(lang)
    idx = kv.key_to_index.get(norm)
    if idx is None:
        return {**out, 'state': 'not_in_vocabulary'}
    q = np.asarray(kv.vectors[idx], dtype=np.float32)
    sims = (kv.vectors @ q) / (norms * np.linalg.norm(q))
    order = np.lexsort((np.arange(len(sims)), -sims))      # descending cosine, ties by index
    kept = []; dropped_latin = dropped_screen = 0
    for j in order:
        if j == idx:
            continue
        w = kv.index_to_key[j]
        if lang == 'zh' and _LATIN_JUNK.match(w):
            dropped_latin += 1; continue
        if screened(w, lang, extra_screen):
            dropped_screen += 1; continue
        kept.append({'word': w, 'cos': float(sims[j])})
        if len(kept) == k:
            break
    return {**out, 'state': 'ok', 'neighbours': kept, 'dropped_latin': dropped_latin, 'dropped_screen': dropped_screen}
