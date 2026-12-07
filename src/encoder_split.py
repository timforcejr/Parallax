"""hashed train/held-out split manifest, Bible precheck and leak check for the four tiny encoders.

Frozen target space T = the `langdiff.py` 300-d space (ENmod top-20k unit vectors; ES/HI/ZH top-20k mapped by the
pinned Ws). Held-out dictionary pairs are 's `_heldout_pairs` test splits; they are never Stage-2 targets in ANY
language: both sides are excluded, and so is every candidate whose T vector has cosine >= NEIGHBOUR_COS with any held-out
T vector (all languages, both sides). Bible chapters: every HELDOUT_CHAPTER_EVERY-th chapter of each book is held out
(chapter number % 5 == 0) and is never trained on (tokenizer, Stage 1 or Stage 2) in any language.

    $NLP_CTX_PYTHON src/encoder_split.py split --out models//split_manifest.json
    $NLP_CTX_PYTHON src/encoder_split.py bible-check            # counts/booleans only, never verse text
The manifest holds word lists (incl. non-Latin scripts): keep it untracked; never print its words.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402

SCHEMA = 'split.1'
LANGS_L = ('es', 'hi', 'zh')
ALL_LANGS = ('en',) + LANGS_L
NEIGHBOUR_COS = 0.95            # pre-registered (scope s2)
HELDOUT_CHAPTER_EVERY = 5       # pre-registered (scope s2)
VPL_LINE = re.compile(r'^([0-9A-Z]{3}) (\d+):(\d+) (.*)$')
# Verse-per-line Bibles known on disk (path relative to repo root; zip members as 'archive.zip::member'). French: on hold.
BIBLES = {
    'en': 'data/raw/zh_bible/eng-web_vpl/eng-web_vpl.txt',
    'zh': 'data/raw/zh_bible/cmn-cu89s_vpl/cmn-cu89s_vpl.txt',
    'hi': 'data/raw/hi_anchor_v1pilot/hin2017_vpl.zip::hin2017_vpl.txt',
    'es': None,
}
FORBIDDEN_PATH_PARTS = ('bad_tra' 'nslation',)


class SplitError(SystemExit):
    pass


def canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, separators=(',', ':')).encode()


def body_sha(body: dict) -> str:
    return hashlib.sha256(canon(body)).hexdigest()


def file_sha(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def guard_path(p) -> None:
    """Fail closed on any private bad-translation path."""
    s = str(p)
    if any(part in s for part in FORBIDDEN_PATH_PARTS):
        raise SplitError('ABORT: forbidden input path (private bad-translation data)')


# ------------------------------------------------------------------ Bibles

def chapter_id(book: str, ch) -> str:
    return f'{book}.{int(ch)}'


def is_heldout_chapter(chapter: str) -> bool:
    return int(chapter.rsplit('.', 1)[1]) % HELDOUT_CHAPTER_EVERY == 0


def parse_vpl_text(text: str) -> dict:
    """{'BOOK c:v': (chapter_id, verse_text)}; unparsable non-empty lines are skipped and counted (key '__bad__')."""
    out, bad = {}, 0
    for raw in text.splitlines():
        line = unicodedata.normalize('NFC', raw.strip())
        if not line:
            continue
        m = VPL_LINE.match(line)
        if not m:
            bad += 1
            continue
        b, c, v, t = m.groups()
        out[f'{b} {int(c)}:{int(v)}'] = (chapter_id(b, c), t.strip())
    out['__bad__'] = bad
    return out


def read_bible(spec: str, root: Path) -> dict | None:
    if spec is None:
        return None
    guard_path(spec)
    if '::' in spec:
        arch, member = spec.split('::', 1)
        p = Path(root) / arch
        if not p.is_file():
            return None
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if n.endswith(member)]
            if not names:
                return None
            text = io.TextIOWrapper(z.open(names[0]), encoding='utf-8').read()
    else:
        p = Path(root) / spec
        if not p.is_file():
            return None
        text = p.read_text(encoding='utf-8')
    d = parse_vpl_text(text)
    d.pop('__bad__')
    return {k: v for k, v in d.items() if v[1]}


def bible_source_sha(spec: str, root: Path) -> str | None:
    if spec is None:
        return None
    p = Path(root) / spec.split('::', 1)[0]
    return file_sha(p) if p.is_file() else None


def bible_check(root: Path = REPO_ROOT, bibles: dict = BIBLES) -> dict:
    """Counts and booleans only (never verse text): per Bible verses/books/chapters, and EN/X shared verse refs."""
    loaded = {lang: read_bible(spec, root) for lang, spec in bibles.items()}
    out = {}
    en = loaded.get('en')
    for lang, d in loaded.items():
        if d is None:
            out[lang] = dict(present=False)
            continue
        chaps = {c for c, _ in d.values()}
        r = dict(present=True, n_verses=len(d), n_books=len({c.split('.')[0] for c in chaps}), n_chapters=len(chaps),
                 n_heldout_chapters=sum(is_heldout_chapter(c) for c in chaps))
        if lang != 'en' and en is not None:
            shared = set(d) & set(en)
            r.update(verse_aligned_with_en=len(shared) > 0, n_shared_verses=len(shared),
                     n_shared_train_verses=sum(not is_heldout_chapter(d[k][0]) for k in shared))
        out[lang] = r
    return out


def aligned_verse_pairs(lang: str, root: Path, bibles: dict = BIBLES, split: str = 'train') -> list:
    """[(ref, chapter, en_text, x_text)] for verses present in both Bibles, restricted to train or held-out chapters."""
    en, x = read_bible(bibles.get('en'), root), read_bible(bibles.get(lang), root)
    if en is None or x is None:
        return []
    want_held = split == 'heldout'
    return [(k, x[k][0], en[k][1], x[k][1]) for k in sorted(set(en) & set(x)) if is_heldout_chapter(x[k][0]) == want_held]


def train_verses(lang: str, root: Path, bibles: dict = BIBLES) -> list:
    """[(chapter, text)] of the language's own Bible, train chapters only (held-out chapters dropped here, at the source)."""
    d = read_bible(bibles.get(lang), root)
    if d is None:
        return []
    return [(c, t) for k, (c, t) in sorted(d.items()) if not is_heldout_chapter(c)]


# ------------------------------------------------------------------ split construction (pure)

def build_split(T: dict, train_pairs: dict, heldout_pairs: dict, bible_chapters: dict | None = None,
                neighbour_cos: float = NEIGHBOUR_COS, extra: dict | None = None) -> dict:
    """Pure split builder.

    T: {lang: (words list, unit float32 (n,300) matrix)} for 'en' and each L (frozen space, already mapped).
    train_pairs / heldout_pairs: {L: [(l_word, en_word), ...]} restricted to the T vocabularies.
    bible_chapters: {lang: [chapter ids]} of Bibles on disk (held-out chapters derived by rule).
    Returns the manifest {'body': ..., 'sha256': ...}.
    """
    idx = {lang: {w: i for i, w in enumerate(ws)} for lang, (ws, _) in T.items()}
    for L in list(train_pairs) + list(heldout_pairs):
        if L not in T or 'en' not in T:
            raise SplitError(f'ABORT: no T space for {L}')
    held = {lang: set() for lang in T}
    for L, P in heldout_pairs.items():
        for lw, ew in P:
            held[L].add(lw)
            held['en'].add(ew)
    # All held-out T vectors, every language and side.
    H = np.vstack([T[lang][1][[idx[lang][w] for w in sorted(held[lang])]] for lang in T if held[lang]])
    cand = {lang: set() for lang in T}
    for L, P in train_pairs.items():
        for lw, ew in P:
            cand[L].add(lw)
            cand['en'].add(ew)
    langs, n_neigh = {}, {}
    for lang in T:
        c = sorted(cand[lang] - held[lang])
        if c and len(H):
            sims = T[lang][1][[idx[lang][w] for w in c]] @ H.T
            near = sims.max(1) >= neighbour_cos
        else:
            near = np.zeros(len(c), bool)
        targets = [w for w, n in zip(c, near) if not n]
        n_neigh[lang] = int(near.sum())
        langs[lang] = dict(train_targets=targets, heldout_words=sorted(held[lang]))
    tgt = {lang: set(v['train_targets']) for lang, v in langs.items()}
    for L in train_pairs:
        langs[L]['train_pairs'] = sorted([lw, ew] for lw, ew in set(train_pairs[L]) if lw in tgt[L] and ew in tgt['en'])
        langs[L]['heldout_pairs'] = sorted([lw, ew] for lw, ew in set(heldout_pairs.get(L, [])))
        langs[L]['dict_en_words'] = sorted({ew for _, ew in train_pairs[L]} | {ew for _, ew in heldout_pairs.get(L, [])})
    bib = {}
    for lang, chs in (bible_chapters or {}).items():
        chs = sorted(set(chs))
        bib[lang] = dict(heldout_chapters=[c for c in chs if is_heldout_chapter(c)],
                         n_train_chapters=sum(not is_heldout_chapter(c) for c in chs))
    body = dict(schema=SCHEMA, neighbour_cos=neighbour_cos, heldout_chapter_every=HELDOUT_CHAPTER_EVERY,
                langs=langs, n_excluded_neighbours=n_neigh, bible=bib, extra=extra or {})
    check_split_disjoint(body)
    return dict(body=body, sha256=body_sha(body))


def check_split_disjoint(body: dict) -> None:
    """Fail closed if any train target is a held-out word of its language (manifest self-consistency)."""
    for lang, v in body['langs'].items():
        if set(v['train_targets']) & set(v['heldout_words']):
            raise SplitError(f'ABORT: split leak inside manifest ({lang})')
        for lw, ew in v.get('train_pairs', []):
            if lw in body['langs'][lang]['heldout_words'] or ew in body['langs']['en']['heldout_words']:
                raise SplitError(f'ABORT: held-out word in train pairs ({lang})')


def write_manifest(man: dict, out: Path) -> str:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(man, ensure_ascii=True, sort_keys=True) + '\n')
    return man['sha256']


def write_targets(T: dict, path: Path) -> str:
    """Frozen T vectors (all languages, the 20k vocabularies) next to the manifest; returns its sha256."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrs = {}
    for lang, (ws, M) in T.items():
        arrs[f'words_{lang}'] = np.asarray(ws, dtype=str)
        arrs[f'vecs_{lang}'] = np.asarray(M, dtype=np.float32)
    with open(path, 'wb') as f:
        np.savez(f, **arrs)
    return file_sha(path)


def load_manifest(path, want_sha: str | None = None) -> dict:
    """Fail closed: missing file, body hash mismatch, or mismatch with an expected hash."""
    p = Path(path)
    if not p.is_file():
        raise SplitError('ABORT: split manifest missing')
    man = json.loads(p.read_text())
    if man.get('body', {}).get('schema') != SCHEMA:
        raise SplitError('ABORT: split manifest schema')
    got = body_sha(man['body'])
    if got != man.get('sha256'):
        raise SplitError('ABORT: split manifest hash mismatch (edited after write)')
    if want_sha is not None and got != want_sha:
        raise SplitError('ABORT: split manifest hash differs from the one recorded at training')
    check_split_disjoint(man['body'])
    return man


# ------------------------------------------------------------------ verse-target exclusion

def heldout_words_all(body: dict) -> set:
    """Every held-out dictionary word, all languages and both sides (strings; EN verse words are compared to these)."""
    out = set()
    for v in body['langs'].values():
        out.update(v['heldout_words'])
        for lw, ew in v.get('heldout_pairs', []):
            out.update((lw, ew))
    return out


def verse_exclusion(body: dict, T: dict | None = None, neighbour_cos: float | None = None) -> tuple:
    """EN words that may never enter a Stage-2 verse target: every held-out word (any language, either side) and, if
    the frozen space T {lang: (words, unit matrix)} is given, every EN word whose T vector has cosine >= neighbour_cos
    with any held-out T vector (all languages; the same rule as Stage-2 targets). Returns (set, counts)."""
    held = heldout_words_all(body)
    neigh = set()
    if T is not None and 'en' in T:
        nc = body.get('neighbour_cos', NEIGHBOUR_COS) if neighbour_cos is None else neighbour_cos
        hv = []
        for lang, (ws, M) in T.items():
            hw = set(body['langs'].get(lang, {}).get('heldout_words', []))
            ii = [i for i, w in enumerate(ws) if w in hw]
            if ii:
                hv.append(np.asarray(M[ii], np.float32))
        ews, EM = T['en']
        if hv:
            H = np.vstack(hv)
            mx = np.full(len(ews), -np.inf, np.float32)
            for i in range(0, len(ews), 4096):
                mx[i:i + 4096] = (np.asarray(EM[i:i + 4096], np.float32) @ H.T).max(1)
            neigh = {w for w, m in zip(ews, mx) if m >= nc and w not in held}
    return held | neigh, dict(n_heldout_strings=len(held), n_en_neighbours=len(neigh))


def load_targets_npz(path) -> dict:
    """{lang: (words, matrix)} from a split targets npz (caller verifies its sha against the manifest)."""
    with np.load(path, allow_pickle=False) as z:
        langs = [k[len('words_'):] for k in z.files if k.startswith('words_')]
        return {lg: (z[f'words_{lg}'].tolist(), z[f'vecs_{lg}']) for lg in langs}


def verse_targets(verse_pairs, en_t: dict, excluded: set, tokenize, min_words: int = 3, max_len: int = 128):
    """Stage-2 verse targets: unit mean of T[en word] over the EN verse's in-vocabulary words NOT in `excluded`
    (held-out words dropped BEFORE averaging). Returns ([(chapter, x_tokens, target, en_words)], counts)."""
    vt = []
    c = dict(n_verse_pairs=len(verse_pairs), n_verses_kept=0, n_verses_dropped_short=0, n_en_tokens_in_vocab=0,
             n_en_tokens_excluded=0, n_en_tokens_kept=0)
    kept_w, excl_w = set(), set()
    for _, ch, en_text, x_text in verse_pairs:
        iv = [w for w in tokenize(en_text) if w in en_t]
        ew = [w for w in iv if w not in excluded]
        c['n_en_tokens_in_vocab'] += len(iv)
        c['n_en_tokens_excluded'] += len(iv) - len(ew)
        excl_w.update(w for w in iv if w in excluded)
        xs = x_text.split()
        if len(ew) >= min_words and xs:
            m = np.mean([en_t[w] for w in ew], 0)
            vt.append((ch, xs[:max_len], m / np.linalg.norm(m), tuple(sorted(set(ew)))))
            c['n_en_tokens_kept'] += len(ew)
            kept_w.update(ew)
        else:
            c['n_verses_dropped_short'] += 1
    c.update(n_verses_kept=len(vt), n_distinct_en_words_kept=len(kept_w), n_distinct_en_words_excluded=len(excl_w))
    if kept_w & excluded:
        raise SplitError('LEAK: held-out word in verse targets')
    return vt, c


# ------------------------------------------------------------------ leak check

def check_leak(body: dict, lang: str, batch_log_records, verse_excluded: set | None = None) -> dict:
    """Fail closed if any held-out word (this language) was a Stage-2 target, any held-out word (any language, either
    side; plus `verse_excluded` if given) entered a Stage-2 verse target, or any held-out Bible chapter (any language:
    the rule is by chapter number) appeared in any training batch. Stage-2 records must log their verse-target word set
    (`n_verse_samples` + `verse_words`): logs from before F1 are refused. Returns counts."""
    held_w = set(body['langs'][lang]['heldout_words'])
    v_excl = heldout_words_all(body) | set(verse_excluded or ())
    n_rec, n_words, n_chaps, n_vw, n_vs = 0, 0, 0, 0, 0
    for rec in batch_log_records:
        n_rec += 1
        ws, cs = set(rec.get('words', [])), set(rec.get('chapters', []))
        vw = set(rec.get('verse_words', []))
        n_words += len(ws)
        n_chaps += len(cs)
        n_vw += len(vw)
        if rec.get('stage') == 2 and 'n_verse_samples' not in rec:
            raise SplitError(f'LEAK: Stage-2 batch log has no verse-target word set (pre-F1 log; retrain) ({lang})')
        n_vs += int(rec.get('n_verse_samples', 0))
        if rec.get('n_verse_samples', 0) and not vw:
            raise SplitError(f'LEAK: verse term used but its target words were not logged ({lang})')
        bad_w = ws & held_w
        bad_v = vw & v_excl
        bad_c = {c for c in cs if is_heldout_chapter(c)}
        if bad_w or bad_c or bad_v:
            raise SplitError(f'LEAK: {len(bad_w)} held-out words, {len(bad_v)} held-out verse-target words and '
                             f'{len(bad_c)} held-out chapters in training batches '
                             f'({lang}, stage {rec.get("stage")}, steps {rec.get("steps")})')
        if not ws <= set(body['langs'][lang]['train_targets']):
            raise SplitError(f'LEAK: non-target words used as Stage-2 targets ({lang})')
    if n_rec == 0:
        raise SplitError('ABORT: empty batch log (no usable data is a failure)')
    return dict(n_records=n_rec, n_word_entries=n_words, n_chapter_entries=n_chaps, n_verse_word_entries=n_vw,
                n_verse_samples=n_vs, leak=False)


def read_batch_log(path) -> list:
    p = Path(path)
    if not p.is_file():
        raise SplitError('ABORT: batch log missing')
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]


# ------------------------------------------------------------------ loading the frozen space (pinned, load-only)

def load_frozen_space(root: Path = REPO_ROOT):
    """T vocabularies/matrices + train/held-out dictionary pairs, via 's pinned inputs (sha-verified, fail closed)."""
    import langdiff as LD
    from gensim.models import KeyedVectors
    shas = LD.verify_inputs(LD.PINS, root)
    en = KeyedVectors.load(str(Path(root) / LD.EN_KV), mmap='r')
    en_words = list(en.index_to_key[:LD.VOCAB_N])
    T = {'en': (en_words, LD.unit(np.asarray(en.vectors[:LD.VOCAB_N])))}
    en_idx = {w: i for i, w in enumerate(en_words)}
    trp, hep = {}, {}
    for L, cfg in LD.LANGS.items():
        kv = KeyedVectors.load(str(Path(root) / cfg['kv']), mmap='r')
        W = LD._load_w(Path(root) / cfg['W'])
        lw = list(kv.index_to_key[:LD.VOCAB_N])
        T[L] = (lw, LD.unit(LD.unit(np.asarray(kv.vectors[:LD.VOCAB_N])) @ W))
        l_idx = {w: i for i, w in enumerate(lw)}
        P = LD._heldout_pairs(L, root, en_idx, l_idx)
        hep[L] = [(lw[j], en_words[i]) for i, j in P]
        if L in ('zh', 'es'):
            rel = 'models/shared3d/gate_20261112/anchors.json' if L == 'zh' else 'models/es/anchors3d_kaikki_es.json'
            tr = [tuple(p) for p in json.loads((Path(root) / rel).read_text(encoding='utf-8'))['train']]
        else:
            import align
            tr, _ = align.load_seed_dict(Path(root) / 'data/raw/muse/hi-en.0-5000.txt', 'src-en', 'devanagari')
        trp[L] = [(a, b) for a, b in tr if a in l_idx and b in en_idx]
    return T, trp, hep, shas


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('split')
    s.add_argument('--out', required=True)
    s.add_argument('--root', default=str(REPO_ROOT))
    sub.add_parser('bible-check').add_argument('--root', default=str(REPO_ROOT))
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.cmd == 'bible-check':
        print(json.dumps(bible_check(root), indent=1, sort_keys=True))
        return
    T, trp, hep, shas = load_frozen_space(root)
    chaps = {}
    for lang, spec in BIBLES.items():
        d = read_bible(spec, root)
        if d is not None:
            chaps[lang] = [c for c, _ in d.values()]
    extra = dict(inputs=shas, bibles={lang: dict(spec=spec, sha256=bible_source_sha(spec, root)) for lang, spec in BIBLES.items()},
                 vocab_n=len(T['en'][0]))
    man = build_split(T, trp, hep, chaps, extra=extra)
    out = Path(a.out)
    man['body']['extra']['targets_npz_sha256'] = write_targets(T, Path(str(out) + '.targets.npz'))
    man['sha256'] = body_sha(man['body'])
    sha = write_manifest(man, out)
    b = man['body']
    print(json.dumps(dict(sha256=sha, counts={L: {k: len(v) for k, v in d.items()} for L, d in b['langs'].items()},
                          n_excluded_neighbours=b['n_excluded_neighbours'],
                          bible={L: dict(n_heldout=len(v['heldout_chapters']), n_train=v['n_train_chapters']) for L, v in b['bible'].items()}),
                     sort_keys=True))


if __name__ == '__main__':
    main()
