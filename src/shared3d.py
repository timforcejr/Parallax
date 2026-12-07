"""shared 3D space (NLP env, torch CPU): per-language autoencoders, anchor-pinned.

English (ENmod) and Chinese (ZHmod) fastText skip-gram vectors each go through
their own encoder 300 -> 256 -> 3 into one shared 3D space; MUSE zh-en training
anchors are pulled to the same 3D spot. Hindi is held: no hi encoder.

The 3D layout is lossy. Every "far from its translation partner" flag is the
cosine distance in the 300-d Procrustes-aligned space (W_zh, load-only); a 3D
distance is never reported as drift.

    python src/shared3d.py train --run-dir models/shared3d/<name>
    python src/shared3d.py eval --run models/shared3d/<name>     # re-scores, compares the CSV

Library: train_one, evaluate, project(words, lang, run), text_points(en_text,
zh_text, run), word_points(word, lang, run), figure(points). Never import
measure.py or align.py here: they shell out to git at import.
"""
from __future__ import annotations

import os
import sys

if __name__ == '__main__':                      # CPU only, <= 8 BLAS threads
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ.setdefault(_v, '8')

import argparse
import hashlib
import json
import math
import subprocess
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from paths import REPO_ROOT, OUTPUTS_EVAL

SCHEMA = 'shared3d_run.1'
LANGS = ('en', 'zh')
SEEDS = (20261112, 20261113, 20261114)
VOCAB_N = 20_000
DIM, HID, OUT = 300, 256, 3
METHODS = ('pca3', 'ae_raw', 'ae_aligned', 'ae_shuffled')
AE_METHODS = METHODS[1:]
LAMBDA_GRID = tuple((la, ln) for la in (0.3, 1.0, 3.0) for ln in (0.3, 1.0))
VAR_FLOOR = 1.0          # per-language, per-dimension variance floor of the 3D codes
FLOOR_WEIGHT = 10.0
COLLAPSE_FRAC = 0.5      # collapsed if a language's min per-dim variance < 0.5 * floor
STEPS, BATCH, ANCHOR_BATCH, LR, KNN_K = 3000, 1024, 512, 1e-3, 10
VAL_FRAC = 0.10
EVAL_SEED = 74
TRUST_SAMPLE, TRUST_K = 5000, 10
VAL_TRUST_SAMPLE = 2000
N_RANDOM_PAIRS = 100_000
TRUST_SLACK = 0.02       # lambda selection: keep configs within 0.02 of the best val trust
MAX_TEXT_CHARS = 5_000_000
MAX_CAP = 2000
CSV_TOL = 1e-6
DEFAULT_CSV = OUTPUTS_EVAL / 'shared3d.csv'
LOCAL_OUT = REPO_ROOT / 'outputs/local/shared3d'

KV = {'en': ('models/era/enmod/full.kv', 'b233b4c44685006e5886f0d170f016a5bf8b2298d03fae897e9eb10cc1533bb8',
             '941341590a44d8cba3e5925adf2b788b3963318f2e774fc695b4e0032651dbe2'),
      'zh': ('models/zh/zhmod/full.kv', 'df8f6fc9be94590ce0a3e66337f599b05aba47014d86d2a4b92fd4b092d0c590',
             'a02eb51a4e70516510f96d580fd41f588710fd206437d2543a6ffe78e080ccd3')}
W_REL = 'models/align/W_zhmod_to_enmod.npz'
W_PIN = 'd09208366835dd0ccad1a56154b99cc90de8d6260f38eb495d9a8e0b77255ffa'
MUSE_FILES = ('zh-en.0-5000.txt', 'zh-en.5000-6500.txt')

CAPTION = '3D is a lossy layout; distances are measured in 300-d. Shows where meaning moved, not a judgement of the translation.'
FAR_HOVER = 'far from its translation partner in the full 300-d space'
COLOURS = {'en': '#2a78d6', 'zh': '#d6542a'}
CSV_COLS = ['method', 'seed', 'lambda_a', 'lambda_n', 'n_train_pairs', 'n_heldout_pairs', 'r', 'r_train',
            'r_perm_heldout', 'chance_median_dist', 'p1', 'p10', 'n_m2_queries', 'trust_en', 'trust_zh',
            'm4_spearman', 'm4_jaccard_top10', 'm5_spearman', 'var_min_en', 'var_min_zh', 'collapsed']


class Shared3DError(ValueError):
    """Fail-closed refusal (bad input, checksum, leakage, layout)."""


# ------------------------------------------------------------------ inputs

def sha256_file(p) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def _rec(root, rel, want):
    p = Path(root) / rel
    if not p.exists():
        raise Shared3DError(f'missing input: {rel}')
    got = sha256_file(p)
    if got != want:
        raise Shared3DError(f'input sha256 mismatch: {rel}: {got} != {want}')
    return dict(path=rel, sha256=got, mtime=p.stat().st_mtime)


def validate_inputs(root=REPO_ROOT):
    """sha-pin ENmod/ZHmod (.kv + vectors), W_zh and the MUSE files (manifest). Fail closed."""
    recs = []
    for lang in LANGS:
        rel, kv_sha, vec_sha = KV[lang]
        recs += [_rec(root, rel, kv_sha), _rec(root, rel + '.vectors.npy', vec_sha)]
    recs.append(_rec(root, W_REL, W_PIN))
    mf = Path(root) / 'data/raw/muse/manifest.json'
    if not mf.exists():
        raise Shared3DError('missing MUSE manifest')
    byname = {Path(e['file']).name: e['sha256'] for e in json.loads(mf.read_text())['files']}
    for n in MUSE_FILES:
        if n not in byname:
            raise Shared3DError(f'{n} not in MUSE manifest')
        recs.append(_rec(root, f'data/raw/muse/{n}', byname[n]))
    return recs


def load_w(path, pin=W_PIN):
    """W_zh, load-only: sha first, then read; never written here."""
    path = Path(path)
    if not path.exists():
        raise Shared3DError(f'missing W: {path}')
    if sha256_file(path) != pin:
        raise Shared3DError('W sha256 mismatch')
    with np.load(path, allow_pickle=False) as z:
        W = np.array(z['W'], dtype=np.float64)
    if W.shape[0] != W.shape[1] or not np.all(np.isfinite(W)):
        raise Shared3DError('W layout')
    if float(np.max(np.abs(W.T @ W - np.eye(W.shape[0])))) >= 1e-4:
        raise Shared3DError('W not orthogonal')
    return W.astype(np.float32)


def unit(X):
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    if not np.all(np.isfinite(n)) or np.any(n == 0):
        raise Shared3DError('zero or nonfinite vector')
    return X / n


@lru_cache(maxsize=2)
def _kv(lang, root=str(REPO_ROOT)):
    from gensim.models import KeyedVectors
    rel, kv_sha, vec_sha = KV[lang]
    _rec(root, rel, kv_sha); _rec(root, rel + '.vectors.npy', vec_sha)
    kv = KeyedVectors.load(str(Path(root) / rel), mmap='r')
    if kv.vectors.shape[1] != DIM:
        raise Shared3DError(f'unexpected dim: {rel}')
    return kv


def top_vocab(kv, n=VOCAB_N):
    words = list(kv.index_to_key[:n])
    counts = np.asarray([kv.get_vecattr(w, 'count') for w in words], dtype=np.int64)
    if len(words) != n or np.any(np.diff(counts) > 0):
        raise Shared3DError('vocabulary not frequency-sorted or too small')
    return words, unit(kv.vectors[:n]), counts


# ------------------------------------------------------------------ anchors

def assert_disjoint(a_pairs, b_pairs, what='held-out'):
    """Fail closed if any zh or en word of b also occurs in a."""
    az, ae = {z for z, _ in a_pairs}, {e for _, e in a_pairs}
    bad = sum(1 for z, e in b_pairs if z in az or e in ae)
    if bad:
        raise Shared3DError(f'{what} leakage: {bad} pairs share a word with training anchors')
    return dict(n_a=len(a_pairs), n_b=len(b_pairs), shared_words=0)


def split_anchors(train_all, test_all, en_vocab, zh_vocab):
    """Train = in-vocab MUSE 0-5000 pairs. Held-out = in-vocab 5000-6500 pairs minus every
    pair whose zh OR en word is in ANY MUSE 0-5000 pair (stricter than the in-vocab set)."""
    ev, zv = set(en_vocab), set(zh_vocab)
    train = list(dict.fromkeys((z, e) for z, e in train_all if z in zv and e in ev))
    test_iv = list(dict.fromkeys((z, e) for z, e in test_all if z in zv and e in ev))
    tz, te = {z for z, _ in train_all}, {e for _, e in train_all}
    test = [(z, e) for z, e in test_iv if z not in tz and e not in te]
    assert_disjoint(train, test)
    assert_disjoint(list(train_all), test)
    counts = dict(muse_train_pairs=len(train_all), muse_test_pairs=len(test_all), train_in_vocab=len(train),
                  test_in_vocab=len(test_iv), heldout_disjoint=len(test), dropped_shared_word=len(test_iv) - len(test))
    return train, test, counts


def carve_val(train, seed, frac=VAL_FRAC):
    """Validation slice from training anchors, disjoint words: val zh words drawn at random;
    val pairs whose en word is also in a fit pair are dropped from both."""
    zs = sorted({z for z, _ in train})
    rng = np.random.default_rng(seed)
    vz = set(rng.permutation(np.asarray(zs, dtype=object))[:max(1, int(round(frac * len(zs))))].tolist())
    fit = [(z, e) for z, e in train if z not in vz]
    fe = {e for _, e in fit}
    val = [(z, e) for z, e in train if z in vz and e not in fe]
    assert_disjoint(fit, val, 'validation')
    return fit, val


def pair_index(pairs, en_words, zh_words):
    ei = {w: i for i, w in enumerate(en_words)}
    zi = {w: i for i, w in enumerate(zh_words)}
    return np.asarray([(ei[e], zi[z]) for z, e in pairs], dtype=np.int64).reshape(-1, 2)


def knn(X, k=KNN_K, chunk=2048):
    """k nearest neighbours (cosine, X unit-normed), self excluded; ties by index."""
    X = np.asarray(X, dtype=np.float32)
    out = np.empty((len(X), k), dtype=np.int64)
    for s in range(0, len(X), chunk):
        S = X[s:s + chunk] @ X.T
        S[np.arange(len(S)), np.arange(s, s + len(S))] = -np.inf
        part = np.argpartition(-S, k, axis=1)[:, :k]
        vals = np.take_along_axis(S, part, 1)
        order = np.lexsort((part, -vals), axis=1)
        out[s:s + chunk] = np.take_along_axis(part, order, 1)
    return out


# ------------------------------------------------------------------ model

def _torch():
    import torch
    return torch


def make_model(shared=False, in_dim=DIM):
    torch = _torch(); nn = torch.nn
    enc = lambda: nn.Sequential(nn.Linear(in_dim, HID), nn.GELU(), nn.Linear(HID, OUT))
    dec = lambda: nn.Sequential(nn.Linear(OUT, HID), nn.GELU(), nn.Linear(HID, in_dim))

    class AE(nn.Module):
        def __init__(self):
            super().__init__()
            self.shared = shared
            keys = ('shared',) if shared else LANGS
            self.enc = nn.ModuleDict({k: enc() for k in keys})
            self.dec = nn.ModuleDict({k: dec() for k in keys})

        def _k(self, lang):
            if lang not in LANGS:
                raise Shared3DError('lang must be en or zh')
            return 'shared' if self.shared else lang

        def encode(self, x, lang):
            return self.enc[self._k(lang)](x)

        def decode(self, z, lang):
            return self.dec[self._k(lang)](z)
    return AE()


def train_one(X, nbrs, anchors, lam_a, lam_n, seed, shared=False, steps=STEPS, batch=BATCH,
              anchor_batch=ANCHOR_BATCH, lr=LR):
    """X/nbrs: {lang: unit vectors [N,d] / kNN idx [N,k]}; anchors: int [n,2] (en_idx, zh_idx).
    Loss = sum_l [cos recon + lam_n * kNN InfoNCE (Student-t kernel) + floor penalty]
           + lam_a * mean ||E_en(en_i) - E_zh(zh_i)||^2."""
    torch = _torch()
    if len(anchors) == 0:
        raise Shared3DError('no anchors')
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = make_model(shared, X['en'].shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    T = {l: torch.from_numpy(np.ascontiguousarray(X[l], dtype=np.float32)) for l in LANGS}
    A = torch.from_numpy(np.asarray(anchors, dtype=np.int64))
    log = {}
    for step in range(steps):
        total = 0.0
        for l in LANGS:
            n, k = nbrs[l].shape
            b = min(batch, n)
            idx = rng.integers(0, n, b)
            nb = nbrs[l][idx, rng.integers(0, k, b)]
            x = T[l][idx]
            z = model.encode(x, l)
            rec = (1 - torch.nn.functional.cosine_similarity(model.decode(z, l), x, dim=1)).mean()
            zn = model.encode(T[l][nb], l)
            logits = -torch.log1p(torch.cdist(z, zn) ** 2)
            nce = torch.nn.functional.cross_entropy(logits, torch.arange(b))
            floor = torch.relu(VAR_FLOOR - z.var(0)).sum()
            total = total + rec + lam_n * nce + FLOOR_WEIGHT * floor
            if step == steps - 1:
                log[f'rec_{l}'], log[f'nce_{l}'], log[f'floor_{l}'] = float(rec.detach()), float(nce.detach()), float(floor.detach())
        a = A[torch.from_numpy(rng.integers(0, len(A), min(anchor_batch, len(A))))]
        anc = ((model.encode(T['en'][a[:, 0]], 'en') - model.encode(T['zh'][a[:, 1]], 'zh')) ** 2).sum(1).mean()
        total = total + lam_a * anc
        opt.zero_grad(); total.backward(); opt.step()
        if step == steps - 1:
            log['anchor'], log['total'] = float(anc.detach()), float(total.detach())
    model.eval()
    return model, log


def encode_all(model, X, lang, chunk=8192):
    torch = _torch()
    with torch.no_grad():
        T = torch.from_numpy(np.ascontiguousarray(X, dtype=np.float32))
        return np.concatenate([model.encode(T[s:s + chunk], lang).numpy() for s in range(0, len(T), chunk)])


def fit_pca3(Xen, Xzh_al):
    from sklearn.decomposition import PCA
    p = PCA(n_components=OUT, svd_solver='full').fit(np.vstack([Xen, Xzh_al]))
    return dict(mean=p.mean_.astype(np.float64), components=p.components_.astype(np.float64),
                evr=p.explained_variance_ratio_.astype(np.float64))


def pca_project(pca, X):
    return ((np.asarray(X, dtype=np.float64) - pca['mean']) @ pca['components'].T).astype(np.float32)


# ------------------------------------------------------------------ metrics

def _spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def top_decile(v):
    k = max(1, int(math.ceil(0.1 * len(v))))
    return set(np.lexsort((np.arange(len(v)), -np.asarray(v)))[:k].tolist())


def jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else float('nan')


def aligned_cos_dist(Xen, Xzh_al, pairs):
    return (1 - np.einsum('ij,ij->i', Xen[pairs[:, 0]], Xzh_al[pairs[:, 1]])).astype(np.float64)


def chance_pairs(n_en, n_zh, n=N_RANDOM_PAIRS, seed=EVAL_SEED):
    rng = np.random.default_rng(seed)
    return np.stack([rng.integers(0, n_en, n), rng.integers(0, n_zh, n)], 1)


def trust_sample(n, m, seed=EVAL_SEED):
    return np.sort(np.random.default_rng(seed).choice(n, min(m, n), replace=False))


def metrics(Z, data, pairs_test, pairs_train, trust_m=TRUST_SAMPLE):
    """All metrics on held-out pairs (r_train on training anchors). Z: {lang: [N,3]}."""
    from sklearn.manifold import trustworthiness
    d = lambda P: np.linalg.norm(Z['en'][P[:, 0]] - Z['zh'][P[:, 1]], axis=1).astype(np.float64)
    ch = chance_pairs(len(Z['en']), len(Z['zh']))
    chance = float(np.median(d(ch)))
    dt, dtr = d(pairs_test), d(pairs_train)
    perm = np.random.default_rng(EVAL_SEED).permutation(len(pairs_test))
    dperm = d(np.stack([pairs_test[:, 0], pairs_test[perm, 1]], 1))
    gold = {}
    for e, z in pairs_test:
        gold.setdefault(int(z), set()).add(int(e))
    qs = sorted(gold)
    hit1 = hit10 = 0
    for s in range(0, len(qs), 512):
        q = qs[s:s + 512]
        D = ((Z['zh'][q][:, None, :] - Z['en'][None, :, :]) ** 2).sum(-1)
        top = np.argsort(D, axis=1, kind='stable')[:, :10]
        for zi, row in zip(q, top):
            hit1 += int(row[0]) in gold[zi]
            hit10 += bool(gold[zi] & set(row.tolist()))
    tr = {}
    for l in LANGS:
        si = trust_sample(len(Z[l]), trust_m)
        tr[l] = float(trustworthiness(data['X'][l][si], Z[l][si], n_neighbors=TRUST_K))
    cd = aligned_cos_dist(data['X']['en'], data['X_al']['zh'], pairs_test)
    lf = 0.5 * (np.log(data['counts']['en'][pairs_test[:, 0]]) + np.log(data['counts']['zh'][pairs_test[:, 1]]))
    var = {l: float(np.min(np.var(Z[l].astype(np.float64), axis=0))) for l in LANGS}
    return dict(n_train_pairs=len(pairs_train), n_heldout_pairs=len(pairs_test),
                r=float(np.median(dt) / chance), r_train=float(np.median(dtr) / chance),
                r_perm_heldout=float(np.median(dperm) / chance), chance_median_dist=chance,
                p1=hit1 / len(qs), p10=hit10 / len(qs), n_m2_queries=len(qs),
                trust_en=tr['en'], trust_zh=tr['zh'], m4_spearman=_spearman(dt, cd),
                m4_jaccard_top10=jaccard(top_decile(dt), top_decile(cd)), m5_spearman=_spearman(dt, lf),
                var_min_en=var['en'], var_min_zh=var['zh'])


def collapsed(row):
    return int(row['method'] != 'pca3' and min(row['var_min_en'], row['var_min_zh']) < COLLAPSE_FRAC * VAR_FLOOR)


def median_seed(rows, method):
    rs = sorted((r['r'], r['seed']) for r in rows if r['method'] == method)
    if len(rs) != len(SEEDS) and len(rs) % 2 == 0:
        raise Shared3DError(f'need an odd number of seeds for {method}')
    return rs[len(rs) // 2][1]


def gates(rows):
    """Pre-registered gates on the median seed (by r) of each method; branch per directive."""
    get = lambda m, s=None: next(r for r in rows if r['method'] == m and (s is None or r['seed'] == s))
    ms = {m: median_seed(rows, m) for m in AE_METHODS}
    ae, pca, sh = get('ae_raw', ms['ae_raw']), get('pca3'), get('ae_shuffled', ms['ae_shuffled'])
    g = dict(median_seed=ms,
             probe_shuffled_r_ge_090=sh['r'] >= 0.90, probe_train_r_lt_heldout=ae['r_train'] < ae['r'],
             a_r_le_050_and_lt_pca3=ae['r'] <= 0.50 and ae['r'] < pca['r'],
             b_m4_ge_030=ae['m4_spearman'] >= 0.30,
             c_trust_ge_pca3_minus_002=all(ae[f'trust_{l}'] >= pca[f'trust_{l}'] - 0.02 for l in LANGS),
             any_collapsed=any(r['collapsed'] for r in rows if r['method'] == 'ae_raw'),
             m4_lt_010=ae['m4_spearman'] < 0.10,
             m5_abs_gt_m4=abs(ae['m5_spearman']) > ae['m4_spearman'])
    if g['any_collapsed'] or g['m4_lt_010']:
        branch = 'If-regress'
    elif not g['probe_shuffled_r_ge_090'] or g['m5_abs_gt_m4']:
        branch = 'If-confound'
    elif not g['probe_train_r_lt_heldout']:
        branch = 'probe-fail (train r >= held-out r; unlisted, Planner rules)'
    elif not (g['a_r_le_050_and_lt_pca3'] and g['c_trust_ge_pca3_minus_002']):
        branch = 'If-null'
    elif not g['b_m4_ge_030']:
        branch = 'gate-b-fail (unlisted, Planner rules)'
    else:
        branch = 'If-pass'
    g = {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in g.items()}
    return dict(g, branch=branch, default_layout='ae_raw' if branch == 'If-pass' else 'pca3')


# ------------------------------------------------------------------ data + run dir

def build_data(root=REPO_ROOT):
    """Real inputs: top-20k vocab per language, unit vectors, W_zh-aligned zh, MUSE splits."""
    import zh_gates as G
    recs = validate_inputs(root)
    G.check_jieba_version()
    W = load_w(Path(root) / W_REL)
    muse = Path(root) / 'data/raw/muse'
    tr, st_tr = G.load_muse_zh(muse / MUSE_FILES[0])
    te, st_te = G.load_muse_zh(muse / MUSE_FILES[1])
    V = {l: top_vocab(_kv(l, str(root))) for l in LANGS}
    train, test, counts = split_anchors(tr, te, V['en'][0], V['zh'][0])
    counts.update(muse_train_dropped_not_single_token=st_tr['dropped_not_single_token'],
                  muse_test_dropped_not_single_token=st_te['dropped_not_single_token'])
    return assemble(V, train, test, W, counts, recs)


def assemble(V, train, test, W, counts=None, inputs=None):
    """V: {lang: (words, unit vectors, counts)}. Shared by build_data and the toy tests."""
    words = {l: V[l][0] for l in LANGS}
    X = {l: unit(V[l][1]) for l in LANGS}
    fit, val = carve_val(train, SEEDS[0])
    assert_disjoint(train, test)
    data = dict(words=words, X=X, X_al={'en': X['en'], 'zh': unit(X['zh'] @ W)},
                counts={l: np.asarray(V[l][2], dtype=np.int64) for l in LANGS},
                pairs={k: pair_index(p, words['en'], words['zh'])
                       for k, p in (('train', train), ('test', test), ('fit', fit), ('val', val))},
                pair_words=dict(train=train, test=test), counts_log=dict(counts or {}, val_fit=len(fit), val=len(val)),
                inputs=inputs or [])
    data['far_threshold_300d'] = float(np.quantile(aligned_cos_dist(X['en'], data['X_al']['zh'], data['pairs']['test']), 0.9))
    return data


def method_inputs(data, method):
    return data['X_al'] if method == 'ae_aligned' else data['X']


def method_anchors(data, method, seed, key='train'):
    P = data['pairs'][key]
    if method == 'ae_shuffled':
        P = np.stack([P[:, 0], P[np.random.default_rng(seed).permutation(len(P)), 1]], 1)
    return P


def select_lambdas(data, nbrs, steps=STEPS, grid=LAMBDA_GRID):
    """On the validation slice only (fit vs val, disjoint words), before any test number.
    Rule: among configs whose mean val trustworthiness is within TRUST_SLACK of the best,
    take the lowest val ratio r (ties: grid order)."""
    table = []
    ch = chance_pairs(len(data['X']['en']), len(data['X']['zh']))
    for la, ln in grid:
        m, _ = train_one(data['X'], nbrs['raw'], data['pairs']['fit'], la, ln, SEEDS[0], steps=steps)
        Z = {l: encode_all(m, data['X'][l], l) for l in LANGS}
        from sklearn.manifold import trustworthiness
        d = lambda P: np.linalg.norm(Z['en'][P[:, 0]] - Z['zh'][P[:, 1]], axis=1)
        r = float(np.median(d(data['pairs']['val'])) / np.median(d(ch)))
        t = float(np.mean([trustworthiness(data['X'][l][s], Z[l][s], n_neighbors=TRUST_K)
                           for l in LANGS for s in [trust_sample(len(Z[l]), VAL_TRUST_SAMPLE, EVAL_SEED + 1)]]))
        table.append(dict(lambda_a=la, lambda_n=ln, val_r=r, val_trust=t))
    best_t = max(x['val_trust'] for x in table)
    ok = [x for x in table if x['val_trust'] >= best_t - TRUST_SLACK]
    pick = min(ok, key=lambda x: x['val_r'])
    return (pick['lambda_a'], pick['lambda_n']), table


def _git():
    run = lambda *a: subprocess.run(['git', *a], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    return run('rev-parse', 'HEAD'), bool(run('status', '--porcelain'))


def _wfile(run_dir, method, seed):
    return Path(run_dir) / 'weights' / f'{method}_s{seed}.pt'


def train_run(data, run_dir, steps=STEPS, seeds=SEEDS, threads=8, grid=LAMBDA_GRID, log=print):
    """Select lambdas (val only), then train every AE (3 seeds each) and fit PCA3; write the run dir."""
    torch = _torch()
    torch.set_num_threads(threads)
    run_dir = Path(run_dir)
    (run_dir / 'weights').mkdir(parents=True, exist_ok=True)
    nbrs = {'raw': {l: knn(data['X'][l]) for l in LANGS}}
    nbrs['aligned'] = {'en': nbrs['raw']['en'], 'zh': nbrs['raw']['zh']}   # rotation keeps zh neighbours
    (la, ln), table = select_lambdas(data, nbrs, steps, grid)
    log(f'lambdas fixed on validation: lambda_a={la} lambda_n={ln}')
    files, train_logs = {}, {}
    pca = fit_pca3(data['X']['en'], data['X_al']['zh'])
    np.savez(run_dir / 'pca3.npz', **pca)
    files['pca3.npz'] = sha256_file(run_dir / 'pca3.npz')
    for method in AE_METHODS:
        for seed in seeds:
            m, lg = train_one(method_inputs(data, method), nbrs['aligned' if method == 'ae_aligned' else 'raw'],
                              method_anchors(data, method, seed), la, ln, seed, shared=method == 'ae_aligned', steps=steps)
            p = _wfile(run_dir, method, seed)
            torch.save(m.state_dict(), p)
            files[str(p.relative_to(run_dir))] = sha256_file(p)
            train_logs[f'{method}_s{seed}'] = lg
            log(f'trained {method} seed {seed}: ' + json.dumps({k: round(v, 4) for k, v in lg.items()}))
    (run_dir / 'vocab.json').write_text(json.dumps({l: data['words'][l] for l in LANGS}, ensure_ascii=False))
    (run_dir / 'anchors.json').write_text(json.dumps(data['pair_words'], ensure_ascii=False))
    for n in ('vocab.json', 'anchors.json'):
        files[n] = sha256_file(run_dir / n)
    man = dict(schema=SCHEMA, created_utc=datetime.now(timezone.utc).isoformat(), seeds=list(seeds), steps=steps,
               lambda_a=la, lambda_n=ln, lambda_selection=table, var_floor=VAR_FLOOR, vocab_n=len(data['words']['en']),
               counts=data['counts_log'], far_threshold_300d=data['far_threshold_300d'], inputs=data['inputs'],
               files=files, train_logs=train_logs, argv=sys.argv, threads=threads)
    (run_dir / 'manifest.json').write_text(json.dumps(man, indent=2) + '\n')
    return man


def read_manifest(run_dir):
    p = Path(run_dir) / 'manifest.json'
    if not p.exists():
        raise Shared3DError(f'no run manifest in {run_dir}')
    man = json.loads(p.read_text())
    if man.get('schema') != SCHEMA:
        raise Shared3DError('run manifest schema')
    for rel, want in man['files'].items():
        if sha256_file(Path(run_dir) / rel) != want:
            raise Shared3DError(f'run file sha256 mismatch: {rel}')
    return man


def load_model(run_dir, method, seed):
    torch = _torch()
    if method not in AE_METHODS:
        raise Shared3DError(f'unknown AE method {method!r}')
    m = make_model(method == 'ae_aligned')
    m.load_state_dict(torch.load(_wfile(run_dir, method, seed), weights_only=True))
    m.eval()
    return m


def load_pca(run_dir):
    with np.load(Path(run_dir) / 'pca3.npz', allow_pickle=False) as z:
        return {k: z[k] for k in ('mean', 'components', 'evr')}


def codes(run_dir, data, method, seed=None):
    if method == 'pca3':
        p = load_pca(run_dir)
        return {l: pca_project(p, data['X_al'][l]) for l in LANGS}
    m = load_model(run_dir, method, seed)
    X = method_inputs(data, method)
    return {l: encode_all(m, X[l], l) for l in LANGS}


def evaluate(run_dir, data, trust_m=TRUST_SAMPLE):
    """Score every method x seed from the saved run (no words in the rows)."""
    man = read_manifest(run_dir)
    rows = []
    for method in METHODS:
        for seed in ([None] if method == 'pca3' else man['seeds']):
            Z = codes(run_dir, data, method, seed)
            if method != 'pca3':
                local = Path(run_dir) / 'coords'
                local.mkdir(exist_ok=True)
                np.savez(local / f'{method}_s{seed}.npz', **Z)
            tr = method_anchors(data, method, seed) if method == 'ae_shuffled' else data['pairs']['train']
            row = dict(method=method, seed='none' if seed is None else seed,
                       lambda_a=man['lambda_a'] if seed is not None else float('nan'),
                       lambda_n=man['lambda_n'] if seed is not None else float('nan'),
                       **metrics(Z, data, data['pairs']['test'], tr, trust_m))
            row['collapsed'] = collapsed(row)
            rows.append({k: row[k] for k in CSV_COLS})
    return rows, gates(rows)


def write_csv(rows, path):
    import pandas as pd
    df = pd.DataFrame(rows, columns=CSV_COLS)
    text = df.to_csv(index=False)
    if not text.isascii():
        raise Shared3DError('CSV must be ASCII (no words)')
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text)
    return df


def compare_csv(rows, path, tol=CSV_TOL):
    """Max |diff| over numeric columns vs an existing CSV; non-numeric columns must match."""
    import pandas as pd
    old = pd.read_csv(path)
    new = pd.read_csv(__import__('io').StringIO(pd.DataFrame(rows, columns=CSV_COLS).to_csv(index=False)))
    if list(old.columns) != CSV_COLS or len(old) != len(new):
        raise Shared3DError('CSV layout differs')
    worst = 0.0
    for c in CSV_COLS:
        if pd.api.types.is_numeric_dtype(old[c]) and pd.api.types.is_numeric_dtype(new[c]):
            a, b = old[c].to_numpy(float), new[c].to_numpy(float)
            if not np.array_equal(np.isnan(a), np.isnan(b)):
                raise Shared3DError(f'NaN pattern differs: {c}')
            m = np.nanmax(np.abs(a - b)) if np.any(~np.isnan(a)) else 0.0
            worst = max(worst, float(m))
        elif not old[c].astype(str).equals(new[c].astype(str)):
            raise Shared3DError(f'column differs: {c}')
    return worst


def write_provenance(csv_path, run_dir, man, g, stamp=None):
    import gensim, sklearn
    torch = _torch()
    try:
        import faiss; fv = faiss.__version__
    except Exception:
        fv = 'not used'
    git, dirty = _git()
    try:
        run_rel = str(Path(run_dir).resolve().relative_to(REPO_ROOT))
    except ValueError:
        run_rel = str(run_dir)
    side = dict(embeddings=[r for r in man['inputs'] if r['path'].startswith('models/')],
                inputs=man['inputs'], corpus_roots=['models/era/enmod (ENmod)', 'models/zh/zhmod (ZHmod)'],
                seed_dictionary=[f'MUSE {n}' for n in MUSE_FILES], git_hash=git, git_dirty=dirty,
                eval_script='src/shared3d.py', argv=sys.argv, interpreter=sys.executable,
                gensim_version=gensim.__version__, faiss_version=fv, torch_version=torch.__version__,
                sklearn_version=sklearn.__version__, timestamp=datetime.now(timezone.utc).isoformat(),
                output_sha256=sha256_file(csv_path), run_dir=run_rel,
                extra=dict(variant_tag='A', note='shared 3D AE over ENmod/ZHmod; W_zh Procrustes (Variant A) for the 300-d aligned distance and PCA3',
                           W_sha256=W_PIN, seeds=man['seeds'], steps=man['steps'], lambda_a=man['lambda_a'],
                           lambda_n=man['lambda_n'], lambda_selection=man['lambda_selection'], counts=man['counts'],
                           gates=g, run_files=man['files'], **(stamp or {})))
    p = Path(csv_path).with_suffix('.provenance.json')
    text = json.dumps(side, indent=2) + '\n'
    if not text.isascii():
        raise Shared3DError('sidecar must be ASCII')
    p.write_text(text)
    return p


def data_from_run(run_dir, root=REPO_ROOT):
    """Rebuild arrays for a saved run: same pinned inputs, vocab and anchors must match the run."""
    man = read_manifest(run_dir)
    recs = validate_inputs(root)
    if [(r['path'], r['sha256']) for r in recs] != [(r['path'], r['sha256']) for r in man['inputs']]:
        raise Shared3DError('inputs differ from the run manifest')
    W = load_w(Path(root) / W_REL)
    vocab = json.loads((Path(run_dir) / 'vocab.json').read_text(encoding='utf-8'))
    V = {l: top_vocab(_kv(l, str(root)), man['vocab_n']) for l in LANGS}
    if any(V[l][0] != vocab[l] for l in LANGS):
        raise Shared3DError('vocabulary differs from the run')
    aw = json.loads((Path(run_dir) / 'anchors.json').read_text(encoding='utf-8'))
    train, test = [tuple(p) for p in aw['train']], [tuple(p) for p in aw['test']]
    return assemble(V, train, test, W, man['counts'], recs)


# ------------------------------------------------------------------ viewer API

@lru_cache(maxsize=2)
def _run(run_dir):
    return read_manifest(run_dir), None


@lru_cache(maxsize=1)
def _W():
    return load_w(REPO_ROOT / W_REL)


def _layout(run_dir, method, seed):
    man, _ = _run(str(run_dir))
    gpath = Path(run_dir) / 'gates.json'
    g = json.loads(gpath.read_text()) if gpath.exists() else {'default_layout': 'pca3', 'median_seed': {}}
    method = method or g['default_layout']
    if method not in METHODS:
        raise Shared3DError(f'method must be one of {METHODS}')
    if method != 'pca3':
        seed = seed if seed is not None else g['median_seed'].get(method, man['seeds'][len(man['seeds']) // 2])
        if seed not in man['seeds']:
            raise Shared3DError('seed not in run')
    else:
        seed = None
    return method, seed, g


def vectors(words, lang):
    """(found words, raw unit vectors, aligned unit vectors, missing) over the full model vocab."""
    if lang not in LANGS:
        raise Shared3DError('lang must be en or zh')
    if not isinstance(words, (list, tuple)) or not all(isinstance(w, str) and w for w in words):
        raise Shared3DError('words must be a list of nonempty strings')
    kv = _kv(lang)
    found = [w for w in dict.fromkeys(words) if w in kv.key_to_index]
    missing = [w for w in dict.fromkeys(words) if w not in kv.key_to_index]
    if not found:
        return found, np.zeros((0, DIM), np.float32), np.zeros((0, DIM), np.float32), missing
    X = unit(np.asarray(kv.vectors[[kv.key_to_index[w] for w in found]]))
    return found, X, (unit(X @ _W()) if lang == 'zh' else X), missing


@lru_cache(maxsize=4)
def _encoder(run_dir, method, seed):
    return load_pca(run_dir) if method == 'pca3' else load_model(run_dir, method, seed)


def _xyz(run_dir, method, seed, lang, X, Xal):
    enc = _encoder(str(run_dir), method, seed)
    if len(X) == 0:
        return np.zeros((0, OUT), np.float32)
    if method == 'pca3':
        return pca_project(enc, Xal)
    return encode_all(enc, Xal if method == 'ae_aligned' else X, lang)


def project(words, lang, run, method=None, seed=None):
    """3D coordinates of `words` (exact model keys) in a trained run's layout."""
    method, seed, _ = _layout(run, method, seed)
    found, X, Xal, missing = vectors(list(words), lang)
    return dict(method=method, seed=seed, words=found, xyz=_xyz(run, method, seed, lang, X, Xal), missing=missing)


def tokens(text, lang):
    """Training tokenisers (static_lens): en lowercase letter runs; zh NFKC + OpenCC t2s + jieba first."""
    import static_lens as sl
    if not isinstance(text, str):
        raise Shared3DError('text must be a string')
    if len(text) > MAX_TEXT_CHARS:
        raise Shared3DError('text too long')
    if lang == 'zh':
        text = sl._pz.normalize(text)
    elif lang != 'en':
        raise Shared3DError('lang must be en or zh')
    return sl._pp.tokenize(text)


@lru_cache(maxsize=1)
def _muse_pairs():
    import zh_gates as G
    muse = REPO_ROOT / 'data/raw/muse'
    G.verify_muse(muse, list(MUSE_FILES))
    out = []
    for n in MUSE_FILES:
        out += G.load_muse_zh(muse / n)[0]
    return tuple(dict.fromkeys(out))


def _cap_types(toks, lang, cap):
    kv = _kv(lang)
    c = {}
    for t in toks:
        if t in kv.key_to_index:
            c[t] = c.get(t, 0) + 1
    keep = sorted(c, key=lambda w: (-c[w], kv.key_to_index[w]))[:cap]
    return keep, [c[w] for w in keep], len(c)


def _points(en_words, en_counts, zh_words, zh_counts, run, method, seed):
    import pandas as pd
    method, seed, g = _layout(run, method, seed)
    man, _ = _run(str(run))
    sides = {}
    for lang, ws, cs in (('en', en_words, en_counts), ('zh', zh_words, zh_counts)):
        found, X, Xal, _ = vectors(list(ws), lang)
        cnt = dict(zip(ws, cs))
        xyz = _xyz(run, method, seed, lang, X, Xal)
        sides[lang] = dict(words=found, Xal=Xal, xyz=xyz, counts=[cnt.get(w, 1) for w in found])
    en, zh = sides['en'], sides['zh']
    D = 1 - en['Xal'] @ zh['Xal'].T if len(en['words']) and len(zh['words']) else np.zeros((len(en['words']), len(zh['words'])))
    ei = {w: i for i, w in enumerate(en['words'])}; zi = {w: i for i, w in enumerate(zh['words'])}
    links = [(ei[e], zi[z]) for z, e in _muse_pairs() if e in ei and z in zi]
    dict_part = {('en', i): [] for i in range(len(ei))} | {('zh', j): [] for j in range(len(zi))}
    for i, j in links:
        dict_part[('en', i)].append(j); dict_part[('zh', j)].append(i)
    thr = man['far_threshold_300d']
    frames = {}
    for lang, s, other in (('en', en, zh), ('zh', zh, en)):
        rows = []
        for i, w in enumerate(s['words']):
            dl = D[i] if lang == 'en' else (D[:, i] if D.size else np.zeros(0))
            cand = dict_part[(lang, i)]
            if cand:
                j = min(cand, key=lambda j: dl[j]); kind = 'dictionary'
            elif len(other['words']):
                j = int(np.argmin(dl)); kind = 'nearest other-language word'
            else:
                j, kind = None, 'none'
            dist = float(dl[j]) if j is not None else float('nan')
            rows.append(dict(lang=lang, word=w, count=s['counts'][i], x=float(s['xyz'][i, 0]), y=float(s['xyz'][i, 1]),
                             z=float(s['xyz'][i, 2]), partner=other['words'][j] if j is not None else '',
                             partner_kind=kind, dist300=dist, far=bool(dist >= thr) if j is not None else False))
        frames[lang] = pd.DataFrame(rows, columns=['lang', 'word', 'count', 'x', 'y', 'z', 'partner', 'partner_kind', 'dist300', 'far'])
    lk = pd.DataFrame([dict(en=i, zh=j, dist300=float(D[i, j])) for i, j in links], columns=['en', 'zh', 'dist300'])
    exploratory = method != 'pca3' and g.get('branch') != 'If-pass'
    return dict(method=method, seed=seed, exploratory=exploratory, en=frames['en'], zh=frames['zh'], links=lk,
                far_threshold_300d=thr, branch=g.get('branch', 'not evaluated'))


def _check_cap(cap):
    if isinstance(cap, bool) or not isinstance(cap, int) or not 1 <= cap <= MAX_CAP:
        raise Shared3DError(f'cap must be an int in 1..{MAX_CAP}')


def text_points(en_text, zh_text, run, method=None, seed=None, cap=MAX_CAP):
    """Points for a sentence pair or a local book: each side capped to its `cap` most frequent in-vocab types."""
    _check_cap(cap)
    if not isinstance(en_text, str) or not isinstance(zh_text, str):
        raise Shared3DError('en_text and zh_text must be strings')
    if not en_text.strip() and not zh_text.strip():
        raise Shared3DError('both texts empty')
    ew, ec, en_types = _cap_types(tokens(en_text, 'en'), 'en', cap)
    zw, zc, zh_types = _cap_types(tokens(zh_text, 'zh'), 'zh', cap)
    out = _points(ew, ec, zw, zc, run, method, seed)
    out.update(in_vocab_types=dict(en=en_types, zh=zh_types), cap=cap)
    return out


def word_points(word, lang, run, k=10, method=None, seed=None):
    """One word, its k nearest same-language words (top-20k pool, 300-d), its dictionary
    translations (or nearest other-language word) and their k neighbours."""
    if lang not in LANGS or not isinstance(word, str) or not word.strip():
        raise Shared3DError('need a nonempty word and lang en|zh')
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 50:
        raise Shared3DError('k must be an int in 1..50')
    man, _ = _run(str(run))
    vocab = json.loads((Path(run) / 'vocab.json').read_text(encoding='utf-8'))
    toks = tokens(word, lang)
    if len(toks) != 1:
        raise Shared3DError('input is not one token under the training tokeniser')
    w = toks[0]
    other = 'zh' if lang == 'en' else 'en'
    pool = {l: vectors(vocab[l], l) for l in LANGS}

    def nn(vec_al, l, n):
        sims = pool[l][2] @ vec_al
        return [pool[l][0][j] for j in np.argsort(-sims, kind='stable')[:n]]
    found, _, wal, _ = vectors([w], lang)
    if not found:
        raise Shared3DError('not_in_vocabulary')
    same = [x for x in nn(wal[0], lang, k + 1) if x != w][:k]
    tr = [e if lang == 'zh' else z for z, e in _muse_pairs() if (z if lang == 'zh' else e) == w]
    tr = [t for t in dict.fromkeys(tr) if vectors([t], other)[0]][:5] or nn(wal[0], other, 1)
    words = {lang: [w] + same, other: list(tr)}
    for t in tr:
        words[other] += nn(vectors([t], other)[2][0], other, k + 1)[1:]
    words = {l: list(dict.fromkeys(v)) for l, v in words.items()}
    out = _points(words['en'], [1] * len(words['en']), words['zh'], [1] * len(words['zh']), run, method, seed)
    out.update(query=w, lang=lang)
    return out


def figure(points, title=None, max_labels=60):
    """plotly 3D scatter: en one colour, zh another, dictionary pairs as thin lines, far points larger."""
    import plotly.graph_objects as go
    fig = go.Figure()
    en, zh, lk = points['en'], points['zh'], points['links']
    if len(lk):
        xs, ys, zs = [], [], []
        for i, j in zip(lk['en'], lk['zh']):
            xs += [en.x[i], zh.x[j], None]; ys += [en.y[i], zh.y[j], None]; zs += [en.z[i], zh.z[j], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode='lines', line=dict(color='#999999', width=1),
                                   name='dictionary pair', hoverinfo='skip', opacity=0.5))
    names = {'en': 'English (ENmod)', 'zh': 'Chinese (ZHmod)'}
    for lang, df in (('en', en), ('zh', zh)):
        if not len(df):
            continue
        hover = [f'<b>{w}</b> ({names[lang]})<br>partner: {p} ({k})<br>300-d cosine distance {d:.3f}'
                 + (f'<br><i>{FAR_HOVER}</i>' if f else '')
                 for w, p, k, d, f in zip(df.word, df.partner, df.partner_kind, df.dist300, df.far)]
        lab = len(df) <= max_labels
        fig.add_trace(go.Scatter3d(x=df.x, y=df.y, z=df.z, mode='markers+text' if lab else 'markers',
                                   text=list(df.word) if lab else None, hovertext=hover, hoverinfo='text',
                                   textfont=dict(size=10, color=COLOURS[lang]), name=names[lang],
                                   marker=dict(size=[9 if f else 3 for f in df.far], color=COLOURS[lang],
                                               opacity=0.8, line=dict(width=0))))
    lay = {'pca3': 'PCA3 of the Procrustes-aligned space', 'ae_raw': 'per-language autoencoders',
           'ae_aligned': 'shared autoencoder on aligned input (ablation)', 'ae_shuffled': 'shuffled-anchor control'}[points['method']]
    lay += ' (exploratory)' if points.get('exploratory') or points['method'] in ('ae_aligned', 'ae_shuffled') else ''
    fig.update_layout(title=dict(text=(title or 'Shared 3D layout') + f'<br><sup>{lay}. {CAPTION}</sup>'),
                      height=700, margin=dict(l=0, r=0, t=80, b=0), legend=dict(itemsizing='constant'),
                      scene=dict(xaxis_title='', yaxis_title='', zaxis_title=''))
    return fig


def export_html(fig, name):
    if not isinstance(name, str) or not name or '/' in name or name.startswith('.'):
        raise Shared3DError('plain file name only')
    LOCAL_OUT.mkdir(parents=True, exist_ok=True)
    p = LOCAL_OUT / (name if name.endswith('.html') else name + '.html')
    fig.write_html(str(p), include_plotlyjs='cdn')
    return p


# ------------------------------------------------------------------ CLI

def _finish(run_dir, data, csv_path, write, stamp):
    rows, g = evaluate(run_dir, data)
    (Path(run_dir) / 'gates.json').write_text(json.dumps(g, indent=2) + '\n')
    if write:
        write_csv(rows, csv_path)
        write_provenance(csv_path, run_dir, read_manifest(run_dir), g, stamp)
        print(f'wrote {csv_path} (+ .provenance.json)')
    else:
        worst = compare_csv(rows, csv_path)
        print(f'max |diff| vs {csv_path}: {worst:.3g} (tol {CSV_TOL})')
        if worst > CSV_TOL:
            raise SystemExit(1)
    print(json.dumps(g, indent=2))
    return rows, g


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train')
    t.add_argument('--run-dir', required=True)
    t.add_argument('--csv', default=str(DEFAULT_CSV))
    t.add_argument('--steps', type=int, default=STEPS)
    t.add_argument('--threads', type=int, default=8)
    e = sub.add_parser('eval')
    e.add_argument('--run', required=True)
    e.add_argument('--csv', default=str(DEFAULT_CSV))
    e.add_argument('--write', action='store_true', help='overwrite the CSV + sidecar instead of comparing')
    e.add_argument('--threads', type=int, default=8)
    a = ap.parse_args(argv)
    if not 1 <= a.threads <= 8:
        raise SystemExit('ABORT: --threads must be 1..8')
    import provstamp
    stamp = provstamp.start_stamp()
    _torch().set_num_threads(a.threads)
    if a.cmd == 'train':
        if a.steps < 1:
            raise SystemExit('ABORT: --steps must be >= 1')
        rd = Path(a.run_dir)
        if (rd / 'manifest.json').exists():
            raise SystemExit(f'ABORT: {rd} already holds a run; use a new --run-dir')
        data = build_data()
        print('anchors: ' + json.dumps(data['counts_log']))
        train_run(data, rd, steps=a.steps, threads=a.threads)
        _finish(rd, data, a.csv, True, stamp)
    else:
        data = data_from_run(a.run)
        _finish(a.run, data, a.csv, a.write, stamp)


if __name__ == '__main__':
    main()
