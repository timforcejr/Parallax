"""Drift Lens 3D view backend (NLP env, runs inside src/demo_worker.py; local only).

Frozen layout: PCA3 of the Procrustes EN/ZH space (models/shared3d/gate_20261112/pca3.npz, sha 04106490),
fitted once on the public-model top-20k vocabularies; nothing is refit per request. Outliers are read from the
300-d aligned cosine distance, never from the 3D picture. Reuses the resident
ENmod/ZHmod of static_lens (no second copy). Returns numbers (and the sentence's own tokens as labels), never
vectors; typed text is never logged or written.

    points(en, zh)      -> dict (the /points reply)
    points_es(en, es)   -> dict
    points_hi(en, hi)   -> dict
    layout_info()       -> dict (run-dir manifest block: layout sha, evr, far threshold, input shas)
    python src/demo3d.py --build-examples     # rewrite demo/site/examples/3d.json (numbers only)
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np

from paths import REPO_ROOT
import shared3d as s3
import static_lens as sl

SCHEMA = 1
RUN_REL = 'models/shared3d/gate_20261112'
PCA_SHA256 = '0410649005009a67606420c89fc76e2a2ebb5813c972c66822c3b620134d9b15'
FAR_THRESHOLD = 0.6128                     # q90 of held-out MUSE pair distances (full 300-d)
CAP = 150                                  # most frequent in-vocab types per side (sentence mode)
MAX_CHARS = 1000
RUN = REPO_ROOT / RUN_REL
EXAMPLES = REPO_ROOT / 'demo/site/examples'
LANG_CODE = {'en': 0, 'zh': 1}


class Demo3DError(ValueError):
    """Refusal with a stable code: layout_unavailable, invalid_input, empty, too_long."""
    def __init__(self, code):
        super().__init__(code); self.code = code


_FAIL = []


def _ready():
    """Fail closed on every pinned input once (a failure is remembered, never re-hashed per request)."""
    if _FAIL:
        raise Demo3DError('layout_unavailable')
    try:
        return _ready_once()
    except Demo3DError:
        _FAIL.append(1); raise


@lru_cache(maxsize=1)
def _ready_once():
    """Validate every pinned input; reuse static_lens' resident kv (mmap) for shared3d."""
    try:
        recs = s3.validate_inputs(REPO_ROOT)
        if s3.sha256_file(RUN / 'pca3.npz') != PCA_SHA256:
            raise s3.Shared3DError('pca3 sha256 mismatch')
        man = s3.read_manifest(RUN)
        if abs(man['far_threshold_300d'] - FAR_THRESHOLD) > 5e-5:
            raise s3.Shared3DError('far threshold differs from its pinned value')
        s3._W()                                            # W_zh sha-pinned, orthogonality checked
        s3._kv = lambda lang, root=None: sl._load(lang)[0]     # one resident copy of ENmod/ZHmod
        s3._muse_pairs()                                   # MUSE sha-checked, dictionary links
        pca = s3.load_pca(RUN)
    except (s3.Shared3DError, OSError, ValueError, KeyError):
        raise Demo3DError('layout_unavailable')
    return dict(inputs={r['path']: r['sha256'] for r in recs}, pca3_sha256=PCA_SHA256, evr=[float(x) for x in pca['evr']],
                far_threshold_300d=float(man['far_threshold_300d']), run=RUN_REL, vocab_n=man['vocab_n'], w_sha256=s3.W_PIN)


def layout_info():
    return dict(_ready(), schema_version=SCHEMA, layout='pca3', cap=CAP)


def _check(en, zh):
    if not isinstance(en, str) or not isinstance(zh, str):
        raise Demo3DError('invalid_input')
    if not en.strip() or not zh.strip():
        raise Demo3DError('empty')
    if len(en) > MAX_CHARS or len(zh) > MAX_CHARS:
        raise Demo3DError('too_long')


def _r(x):
    return None if x is None or not np.isfinite(x) else round(float(x), 6)


def points(en, zh, cap=CAP):
    """Sentence mode: per in-vocab token type {id, lang, token_index, word, x, y, z, is_dictionary_pair,
    partner (point id or -1), dist300, far}. Far is decided on the 300-d aligned cosine distance only."""
    _check(en, zh)
    info = _ready()
    try:
        raw = s3.text_points(en, zh, RUN, method='pca3', cap=cap)
    except s3.Shared3DError:
        raise Demo3DError('invalid_input')
    toks = {'en': s3.tokens(en, 'en'), 'zh': s3.tokens(zh, 'zh')}
    rows = []
    for lang in ('en', 'zh'):
        df = raw[lang]
        first = {}
        for i, w in enumerate(toks[lang]):
            first.setdefault(w, i)
        for r in df.itertuples():
            rows.append(dict(lang=lang, word=r.word, token_index=first[r.word], x=r.x, y=r.y, z=r.z, partner_word=r.partner,
                             is_pair=r.partner_kind == 'dictionary', dist=r.dist300, far=bool(r.far)))
    rows.sort(key=lambda r: (LANG_CODE[r['lang']], r['token_index']))
    ids = {(r['lang'], r['word']): i for i, r in enumerate(rows)}
    out = []
    for i, r in enumerate(rows):
        other = 'zh' if r['lang'] == 'en' else 'en'
        out.append(dict(id=i, lang=r['lang'], token_index=r['token_index'], word=r['word'], x=_r(r['x']), y=_r(r['y']), z=_r(r['z']),
                        is_dictionary_pair=r['is_pair'], partner=ids.get((other, r['partner_word']), -1) if r['partner_word'] else -1,
                        dist300=_r(r['dist']), far=r['far']))
    return dict(schema_version=SCHEMA, layout=dict(id='pca3', pca3_sha256=info['pca3_sha256'][:8], evr=[round(x, 6) for x in info['evr']],
                                                  far_threshold_300d=round(info['far_threshold_300d'], 4)),
                cap=cap, tokens=dict(en=len(toks['en']), zh=len(toks['zh'])), in_vocab_types=raw['in_vocab_types'], points=out)


# ------------------------------------------------------------------ EN/ES (frozen PCA3 on cc.es.300 + ENmod)

ES_RUN_REL = 'models/shared3d/es_20261113'
ES_RUN = REPO_ROOT / ES_RUN_REL
ES_FREEZE = REPO_ROOT / 'outputs/eval/freeze/freeze_es3d.json'
ES_PINS = {}                                   # filled from the committed freeze_es3d.json (sha-pinned below)
ES_FREEZE_SHA256 = '8908d610b63a5726ac634841d1294328cddea3c0e0608019748df183b6597358'
ES_W_REL = 'models/es/W_cces300_identical_sl_p71a.npz'
ES_LANG_CODE = {'en': 0, 'es': 1}


def _es_tokens(text, lang):
    import unicodedata
    from preprocess_zh import _pp
    if len(text) > MAX_CHARS:
        raise Demo3DError('too_long')
    if lang == 'hi':                                      # the HImod training path (NFC, ZWJ/ZWNJ strip, letter/mark runs)
        return _pp.tokenize(text, script='devanagari')
    if lang == 'es':
        text = unicodedata.normalize('NFC', text)
    return _pp.tokenize(text)


@lru_cache(maxsize=1)
def _ready_es_once():
    """Validate every pinned ES input once (freeze_es3d.json sha, basis, W, dictionary pairs); reuse static_lens' kv."""
    try:
        if s3.sha256_file(ES_FREEZE) != ES_FREEZE_SHA256:
            raise s3.Shared3DError('freeze_es3d sha256 mismatch')
        fz = json.loads(ES_FREEZE.read_text())
        if s3.sha256_file(ES_RUN / 'pca3.npz') != fz['basis_sha256']:
            raise s3.Shared3DError('es pca3 sha256 mismatch')
        if s3.sha256_file(REPO_ROOT / fz['dictionary_pairs']['path']) != fz['dictionary_pairs']['sha256']:
            raise s3.Shared3DError('es dictionary sha256 mismatch')
        W = s3.load_w(REPO_ROOT / ES_W_REL, pin=fz['inputs'][ES_W_REL])
        if sl.MODELS['es']['kv'] != 'models/es/cc_es300_top50k.kv':
            raise s3.Shared3DError('es static space is not cc.es.300')
        pca = s3.load_pca(ES_RUN)
        pairs = frozenset(tuple(p) for p in json.loads((REPO_ROOT / fz['dictionary_pairs']['path']).read_text(encoding='utf-8')))
    except (s3.Shared3DError, OSError, ValueError, KeyError):
        raise Demo3DError('layout_unavailable')
    f = fz['fidelity_kaikki_test']
    return dict(W=W, pca=pca, pairs=pairs, thr=float(fz['far_threshold_300d']), canvas=bool(fz['display_bar']['pass']),
                info=dict(pca3_sha256=fz['basis_sha256'], evr=[float(x) for x in pca['evr']], far_threshold_300d=float(fz['far_threshold_300d']),
                          run=ES_RUN_REL, w_sha256=fz['inputs'][ES_W_REL], freeze_es3d_sha256=ES_FREEZE_SHA256,
                          fidelity=dict(trust_en=f['trust_en'], trust_es=f['trust_es'], m4=f['m4'], probe=f['probe'], r_fm=f['r_fm'],
                                        n_pairs=f['n_pairs'], split='held-out Kaikki es-en test pairs'),
                          display_bar=dict(trust_min=0.70, m4_min=0.30, canvas=bool(fz['display_bar']['pass']))))


_FAIL_ES = []


def _ready_es():
    if _FAIL_ES:
        raise Demo3DError('layout_unavailable')
    try:
        return _ready_es_once()
    except Demo3DError:
        _FAIL_ES.append(1); raise


def layout_info_es():
    return dict(_ready_es()['info'], schema_version=SCHEMA, layout='pca3', pair='es', cap=CAP)


def _side(text, lang, cap):
    kv = sl._load(lang)[0]
    toks = _es_tokens(text, lang)
    c = {}
    for t in toks:
        if t in kv.key_to_index:
            c[t] = c.get(t, 0) + 1
    keep = sorted(c, key=lambda w: (-c[w], kv.key_to_index[w]))[:cap]
    X = s3.unit(np.asarray(kv.vectors[[kv.key_to_index[w] for w in keep]])) if keep else np.zeros((0, s3.DIM), np.float32)
    return toks, keep, X, len(c)


def points_es(en, es, cap=CAP):
    """EN/ES sentence mode, same reply schema as points(); far = 300-d distance >= the frozen ES cutoff."""
    return _points_pair('es', en, es, cap)


def points_hi(en, hi, cap=CAP):
    """EN/HI sentence mode (live only): same reply schema; far = 300-d distance >= the frozen HI cutoff."""
    return _points_pair('hi', en, hi, cap)


def _points_pair(pair, en, es, cap=CAP):
    """Shared EN/<pair> body; `es` is the other-language text."""
    _check(en, es)
    R = _ready_es() if pair == 'es' else _ready_hi()
    o = pair
    tok, words, X, ntypes = {}, {}, {}, {}
    for lang, text in (('en', en), (o, es)):
        tok[lang], words[lang], X[lang], ntypes[lang] = _side(text, lang, cap)
    Xal = {'en': X['en'], o: s3.unit(X[o] @ R['W']) if len(X[o]) else X[o]}
    xyz = {l: s3.pca_project(R['pca'], Xal[l]) if len(Xal[l]) else np.zeros((0, 3), np.float32) for l in ('en', o)}
    D = 1 - Xal['en'] @ Xal[o].T if len(words['en']) and len(words[o]) else np.zeros((len(words['en']), len(words[o])))
    dict_part = {('en', i): [j for j, s in enumerate(words[o]) if (s, e) in R['pairs']] for i, e in enumerate(words['en'])}
    dict_part.update({(o, j): [i for i, e in enumerate(words['en']) if (s, e) in R['pairs']] for j, s in enumerate(words[o])})
    rows = []
    for lang, other in (('en', o), (o, 'en')):
        first = {}
        for i, w in enumerate(tok[lang]):
            first.setdefault(w, i)
        for i, w in enumerate(words[lang]):
            dl = D[i] if lang == 'en' else (D[:, i] if D.size else np.zeros(0))
            cand = dict_part[(lang, i)]
            if cand:
                j, is_pair = min(cand, key=lambda j: dl[j]), True
            elif len(words[other]):
                j, is_pair = int(np.argmin(dl)), False
            else:
                j, is_pair = None, False
            dist = float(dl[j]) if j is not None else float('nan')
            rows.append(dict(lang=lang, word=w, token_index=first[w], x=float(xyz[lang][i, 0]), y=float(xyz[lang][i, 1]),
                             z=float(xyz[lang][i, 2]), partner_word=words[other][j] if j is not None else '', is_pair=is_pair,
                             dist=dist, far=bool(j is not None and dist >= R['thr'])))
    rows.sort(key=lambda r: (ES_LANG_CODE.get(r['lang'], 1), r['token_index']))
    ids = {(r['lang'], r['word']): i for i, r in enumerate(rows)}
    out = []
    for i, r in enumerate(rows):
        other = o if r['lang'] == 'en' else 'en'
        out.append(dict(id=i, lang=r['lang'], token_index=r['token_index'], word=r['word'], x=_r(r['x']), y=_r(r['y']), z=_r(r['z']),
                        is_dictionary_pair=r['is_pair'], partner=ids.get((other, r['partner_word']), -1) if r['partner_word'] else -1,
                        dist300=_r(r['dist']), far=r['far']))
    info = R['info']
    return dict(schema_version=SCHEMA, pair=pair,
                layout=dict(id='pca3', pca3_sha256=info['pca3_sha256'][:8], evr=[round(x, 6) for x in info['evr']],
                            far_threshold_300d=round(info['far_threshold_300d'], 4),
                            fidelity={k: (round(v, 3) if isinstance(v, float) else v) for k, v in info['fidelity'].items()},
                            canvas=info['display_bar']['canvas']),
                cap=cap, tokens=dict(en=len(tok['en']), **{pair: len(tok[o])}), in_vocab_types=ntypes, points=out)


# ------------------------------------------------------------------ EN/HI (frozen PCA3 on W_hi . HImod + ENmod), live only

HI_RUN_REL = 'models/shared3d/hi_20261113'
HI_RUN = REPO_ROOT / HI_RUN_REL
HI_FREEZE = REPO_ROOT / 'outputs/eval/freeze/freeze_hi3d.json'
HI_FREEZE_SHA256 = '269b4825c377aa34412a84aff4fbe5f252f0bde140d21e64e128ee582d39d784'
HI_W_REL = 'models/align/W_himod_to_enmod.npz'


@lru_cache(maxsize=1)
def _ready_hi_once():
    """Validate every pinned HI input once (freeze_hi3d.json sha, basis, W_hi read-only, dictionary pairs)."""
    try:
        if s3.sha256_file(HI_FREEZE) != HI_FREEZE_SHA256:
            raise s3.Shared3DError('freeze_hi3d sha256 mismatch')
        fz = json.loads(HI_FREEZE.read_text())
        if s3.sha256_file(HI_RUN / 'pca3.npz') != fz['basis_sha256']:
            raise s3.Shared3DError('hi pca3 sha256 mismatch')
        if s3.sha256_file(REPO_ROOT / fz['dictionary_pairs']['path']) != fz['dictionary_pairs']['sha256']:
            raise s3.Shared3DError('hi dictionary sha256 mismatch')
        W = s3.load_w(REPO_ROOT / HI_W_REL, pin=fz['inputs'][HI_W_REL])
        if sl.MODELS['hi']['kv'] != 'models/hi/himod/full.kv' or sl.MODELS['hi']['kv_sha256'] != fz['inputs']['models/hi/himod/full.kv']:
            raise s3.Shared3DError('hi static space is not the pinned HImod')
        pca = s3.load_pca(HI_RUN)
        pairs = frozenset(tuple(p) for p in json.loads((REPO_ROOT / fz['dictionary_pairs']['path']).read_text(encoding='utf-8')))
    except (s3.Shared3DError, OSError, ValueError, KeyError):
        raise Demo3DError('layout_unavailable')
    f = fz['fidelity_heldout']
    return dict(W=W, pca=pca, pairs=pairs, thr=float(fz['far_threshold_300d']), canvas=bool(fz['display_bar']['pass']),
                info=dict(pca3_sha256=fz['basis_sha256'], evr=[float(x) for x in pca['evr']], far_threshold_300d=float(fz['far_threshold_300d']),
                          run=HI_RUN_REL, w_sha256=fz['inputs'][HI_W_REL], freeze_hi3d_sha256=HI_FREEZE_SHA256,
                          fidelity=dict(trust_en=f['trust_en'], trust_hi=f['trust_hi'], m4=f['m4'], probe=f['probe'], r_fm=f['r_fm'],
                                        m4_translit=f['m4_translit'], m4_non_translit=f['m4_non_translit'], translit_share=f['translit_share'],
                                        n_pairs=f['n_pairs'], split='held-out MUSE en-hi.5000-6500 pairs'),
                          display_bar=dict(trust_min=0.70, m4_min=0.30, canvas=bool(fz['display_bar']['pass']))))


_FAIL_HI = []


def _ready_hi():
    if _FAIL_HI:
        raise Demo3DError('layout_unavailable')
    try:
        return _ready_hi_once()
    except Demo3DError:
        _FAIL_HI.append(1); raise


def layout_info_hi():
    return dict(_ready_hi()['info'], schema_version=SCHEMA, layout='pca3', pair='hi', cap=CAP)


# ------------------------------------------------------------------ curated precompute (numbers only)

def curated_entry(d):
    """examples/3d.json entry for one curated example: numbers only, keyed by token index (t)."""
    res = points(d['en'], d['zh'])
    pts = [dict(l=LANG_CODE[p['lang']], t=p['token_index'], x=p['x'], y=p['y'], z=p['z'], p=int(p['is_dictionary_pair']),
                q=p['partner'], d=p['dist300'], f=int(p['far'])) for p in res['points']]
    return dict(n_en=res['tokens']['en'], n_zh=res['tokens']['zh'], points=pts)


def curated_entry_es(d):
    """examples/3d_es.json entry (numbers only): l 0=en 1=es."""
    res = points_es(d['en'], d['es'])
    pts = [dict(l=ES_LANG_CODE[p['lang']], t=p['token_index'], x=p['x'], y=p['y'], z=p['z'], p=int(p['is_dictionary_pair']),
                q=p['partner'], d=p['dist300'], f=int(p['far'])) for p in res['points']]
    return dict(n_en=res['tokens']['en'], n_es=res['tokens']['es'], points=pts)


def build_examples_es(path=EXAMPLES / '3d_es.json'):
    ids = sorted(p.stem for p in EXAMPLES.glob('es-[0-9][0-9]-*.json'))
    ex = {i: curated_entry_es(json.loads((EXAMPLES / (i + '.json')).read_text(encoding='utf-8'))) for i in ids}
    info = layout_info_es()
    doc = dict(schema_version=SCHEMA, pair='es', about='numbers only; l 0=en 1=es, t token index, x y z frozen ES PCA3, p Kaikki dictionary '
                                                     'pair, q partner point index, d 300-d cosine distance, f 1 if d >= far_threshold_300d',
               layout=dict(id='pca3', pca3_sha256=info['pca3_sha256'], evr=[round(x, 6) for x in info['evr']],
                           far_threshold_300d=round(info['far_threshold_300d'], 4), w_sha256=info['w_sha256'],
                           fidelity={k: (round(v, 3) if isinstance(v, float) else v) for k, v in info['fidelity'].items()},
                           canvas=info['display_bar']['canvas']),
               examples=ex)
    path.write_text(json.dumps(doc, indent=1, ensure_ascii=True, allow_nan=False) + '\n', encoding='utf-8')
    return doc


def build_examples(path=EXAMPLES / '3d.json'):
    ids = sorted(p.stem for p in EXAMPLES.glob('[0-9][0-9]-*.json'))
    ex = {}
    for i in ids:
        ex[i] = curated_entry(json.loads((EXAMPLES / (i + '.json')).read_text(encoding='utf-8')))
    info = layout_info()
    doc = dict(schema_version=SCHEMA, about='numbers only; l 0=en 1=zh, t token index, x y z frozen PCA3, p dictionary pair, '
                                            'q partner point index, d 300-d cosine distance, f 1 if d >= far_threshold_300d',
               layout=dict(id='pca3', pca3_sha256=info['pca3_sha256'], evr=[round(x, 6) for x in info['evr']],
                           far_threshold_300d=round(info['far_threshold_300d'], 4), w_sha256=info['w_sha256']),
               examples=ex)
    text = json.dumps(doc, indent=1, ensure_ascii=True, allow_nan=False) + '\n'
    path.write_text(text, encoding='utf-8')
    return doc


if __name__ == '__main__':
    if sys.argv[1:] == ['--build-examples']:
        d = build_examples()
        print('wrote 3d.json:', {k: len(v['points']) for k, v in d['examples'].items()})
    elif sys.argv[1:] == ['--build-examples-es']:
        d = build_examples_es()
        print('wrote 3d_es.json:', {k: len(v['points']) for k, v in d['examples'].items()})
    else:
        raise SystemExit('usage: demo3d.py --build-examples | --build-examples-es')
