"""descriptive language-difference statistics per pair (zh / es / hi) vs EN, 300-d aligned space.

Per pair (EN ENmod top-20000 unit vectors; L = unit(unit L top-20000 . W), frequency order, load-only pinned inputs):
  * centroid_gap      cosine distance between the EN and L mean vectors (bootstrap over words, each language)
  * probe_bal_acc     5-fold CV balanced accuracy of a standardised logistic language-ID probe, 5000 words per language
                      (CI: bootstrap over the pooled out-of-fold predictions)
  * pair_dist/within_dist/pair_ratio  mean 300-d cosine distance of held-out dictionary pairs vs mean distance of random
                      within-language word pairs (EN-EN and L-L averaged); CI: bootstrap over pairs
All CIs are seeded percentile 95% bootstrap intervals. Descriptive only: pairs are NOT comparable across languages
(different embeddings/aligners); no verse text, no word is written. Fail-closed: any missing or sha-mismatched input exits != 0.

    nice -n 19 $NLP_PYTHON src/langdiff.py [--out outputs/eval/_langdiff.csv] [--n-boot 1000] [--root DIR]
Writes the CSV, its .provenance.json sidecar, and an untracked run-dir manifest under<stamp>/.

`--space enc`: gates G-T1..G-+ confound for the four tiny encoders (src/encoder_typevec.py), from hashed final
checkpoints and the hashed split manifest; the default `--space w2v` path above is unchanged.
    nice -n 19 $NLP_CTX_PYTHON src/langdiff.py --space enc --split models//split_manifest.json \
        --enc-runs<ts> [...] [--out outputs/eval/_langdiff_enc.csv] [--outliers-out CSV]
"""
from __future__ import annotations

import os
import sys

if __name__ == '__main__':
    if not any(x.startswith('cuda') for x in sys.argv[1:]):     # GPU only for an explicit `--space enc --device cuda`
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
        os.environ[_v] = '8'

import argparse
import csv
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provstamp  # noqa: E402
from paths import OUTPUTS_EVAL, REPO_ROOT  # noqa: E402

SEED = 87
VOCAB_N = 20_000
PROBE_N = 5_000
N_WITHIN = 20_000
EN_KV = 'models/era/enmod/full.kv'
EN_NPY = 'models/era/enmod/full.kv.vectors.npy'
PINS = {
    EN_KV: 'b233b4c44685006e5886f0d170f016a5bf8b2298d03fae897e9eb10cc1533bb8',
    EN_NPY: '941341590a44d8cba3e5925adf2b788b3963318f2e774fc695b4e0032651dbe2',
    'models/zh/zhmod/full.kv': 'df8f6fc9be94590ce0a3e66337f599b05aba47014d86d2a4b92fd4b092d0c590',
    'models/zh/zhmod/full.kv.vectors.npy': 'a02eb51a4e70516510f96d580fd41f588710fd206437d2543a6ffe78e080ccd3',
    'models/align/W_zhmod_to_enmod.npz': 'd09208366835dd0ccad1a56154b99cc90de8d6260f38eb495d9a8e0b77255ffa',
    'models/shared3d/gate_20261112/anchors.json': '9a3c78c382502df374e3856071f22459cf3f2cca42a2f7f50a11d555e09536cb',
    'models/shared3d/gate_20261112/pca3.npz': '0410649005009a67606420c89fc76e2a2ebb5813c972c66822c3b620134d9b15',
    'models/es/cc_es300_top50k.kv': '4c9f3101844e23aae27d770f5799170be403203fb0d7fe16c0c3c2e6778783e3',
    'models/es/cc_es300_top50k.kv.vectors.npy': '9b915216b42c2b468077552d13a86c2529331d9a7941090dc81e19ba236205f7',
    'models/es/W_cces300_identical_sl_p71a.npz': 'f193d4c9e4b1ed1d79e1d57afa0d6b560e311b086050c0e3064676d8ecc9d19c',
    'models/es/anchors3d_kaikki_es.json': '8c162e34ccb9e0479a969636766b9f16c16ac303137a7c46ee4ff7de84aa10b9',
    'models/shared3d/es_20261113/pca3.npz': 'ac14aa24749a176e9a16dfe5c5c46a669b47204186dd1253b4bcc458f36e8fac',
    'models/hi/himod/full.kv': 'a4a9c3337c204c33f2c305748105c1d7c3f39fd2c09d0d6d3ea338ff418f6deb',
    'models/hi/himod/full.kv.vectors.npy': 'bc097296b3c88686142d8635fb36e1770754875d74fbb75f6e8acab56d14ec9f',
    'models/align/W_himod_to_enmod.npz': '0b8c6a70bead12be4c8a7f2783334c92b26c2c22479eefcd6b0f81c9527fed31',
    'data/raw/muse/en-hi.5000-6500.txt': '9a8e90d957709edad2eb7b3095014bdb171263dce6db4b40901027fc5a976d5f',
    'data/raw/muse/hi-en.0-5000.txt': '99b4d3793b2daafdd81840b6b788b279d87be121a8152b660e4912920e70d6c9',
    'models/shared3d/hi_20261113/pca3.npz': '50f940995a56b584eb06d0814bf273c68a0e7717d0dff5060fc1700b82abef27',
}
LANGS = {
    'zh': dict(kv='models/zh/zhmod/full.kv', W='models/align/W_zhmod_to_enmod.npz', pca3='models/shared3d/gate_20261112/pca3.npz'),
    'es': dict(kv='models/es/cc_es300_top50k.kv', W='models/es/W_cces300_identical_sl_p71a.npz', pca3='models/shared3d/es_20261113/pca3.npz'),
    'hi': dict(kv='models/hi/himod/full.kv', W='models/align/W_himod_to_enmod.npz', pca3='models/shared3d/hi_20261113/pca3.npz'),
}
COLS = ['pair', 'n_words_en', 'n_words_l', 'n_probe_per_lang', 'n_heldout_pairs', 'n_within_pairs', 'n_boot', 'seed',
        'centroid_gap', 'centroid_gap_lo', 'centroid_gap_hi',
        'probe_bal_acc', 'probe_bal_acc_lo', 'probe_bal_acc_hi',
        'pair_dist', 'pair_dist_lo', 'pair_dist_hi',
        'within_dist', 'within_dist_lo', 'within_dist_hi',
        'pair_ratio', 'pair_ratio_lo', 'pair_ratio_hi', 'pca3_sha256']


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def verify_inputs(pins: dict, root: Path) -> dict:
    """Fail closed: SystemExit (!= 0) if any pinned input is missing or its sha256 differs. Returns {rel: sha}."""
    out = {}
    for rel, want in pins.items():
        p = Path(root) / rel
        if not p.is_file():
            raise SystemExit(f'ABORT: missing input {rel}')
        got = sha256(p)
        if got != want:
            raise SystemExit(f'ABORT: sha mismatch {rel}')
        out[rel] = got
    return out


def unit(X):
    X = np.asarray(X, dtype=np.float32)
    n = np.linalg.norm(X, axis=1, keepdims=True)
    if not np.all(np.isfinite(n)) or np.any(n == 0):
        raise SystemExit('ABORT: zero or nonfinite vector')
    return X / n


def _ci(vals):
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def centroid_gap(A, B):
    a, b = A.mean(0), B.mean(0)
    return float(1.0 - a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def boot_centroid_gap(A, B, n_boot, rng):
    out = np.empty(n_boot)
    for i in range(n_boot):
        out[i] = centroid_gap(A[rng.integers(0, len(A), len(A))], B[rng.integers(0, len(B), len(B))])
    return out


def probe(A, B, seed, n_boot, n=PROBE_N, folds=5):
    """CV balanced accuracy + bootstrap CI over out-of-fold predictions."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    rng = np.random.default_rng(seed)
    m = min(n, len(A), len(B))
    a = A[rng.choice(len(A), m, replace=False)]
    b = B[rng.choice(len(B), m, replace=False)]
    X, y = np.vstack([a, b]).astype(np.float64), np.r_[np.zeros(m, int), np.ones(m, int)]
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    pred = cross_val_predict(pipe, X, y, cv=StratifiedKFold(folds, shuffle=True, random_state=seed))
    ok = (pred == y).astype(float)
    ba = float(0.5 * (ok[:m].mean() + ok[m:].mean()))
    bs = np.empty(n_boot)
    for i in range(n_boot):
        ia, ib = rng.integers(0, m, m), rng.integers(0, m, m)
        bs[i] = 0.5 * (ok[:m][ia].mean() + ok[m:][ib].mean())
    return ba, bs, m


def pair_stats(Xen, Xl, P, seed, n_boot, n_within=N_WITHIN):
    """P = (en_idx, l_idx) held-out pairs. Returns dict of point + bootstrap arrays."""
    rng = np.random.default_rng(seed)
    dp = 1.0 - np.einsum('ij,ij->i', Xen[P[:, 0]], Xl[P[:, 1]])
    ia, ib = rng.integers(0, len(Xen), n_within), rng.integers(0, len(Xen), n_within)
    ja, jb = rng.integers(0, len(Xl), n_within), rng.integers(0, len(Xl), n_within)
    dw = 0.5 * ((1.0 - np.einsum('ij,ij->i', Xen[ia], Xen[ib])) + (1.0 - np.einsum('ij,ij->i', Xl[ja], Xl[jb])))
    pm, wm = float(dp.mean()), float(dw.mean())
    bp, bw, br = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
    for i in range(n_boot):
        bp[i] = dp[rng.integers(0, len(dp), len(dp))].mean()
        bw[i] = dw[rng.integers(0, len(dw), len(dw))].mean()
        br[i] = bp[i] / bw[i]
    return dict(pair=pm, within=wm, ratio=pm / wm, b_pair=bp, b_within=bw, b_ratio=br)


def compute_row(name, Xen, Xl, P, seed=SEED, n_boot=1000):
    """All three statistics for one pair; Xen/Xl unit float32 (n,d) arrays."""
    rng = np.random.default_rng(seed)
    cg = centroid_gap(Xen, Xl)
    cg_lo, cg_hi = _ci(boot_centroid_gap(Xen, Xl, n_boot, rng))
    ba, bb, m = probe(Xen, Xl, seed, n_boot)
    ps = pair_stats(Xen, Xl, np.asarray(P), seed, n_boot)
    row = dict(pair=name, n_words_en=len(Xen), n_words_l=len(Xl), n_probe_per_lang=m, n_heldout_pairs=len(P), n_within_pairs=N_WITHIN,
               n_boot=n_boot, seed=seed, centroid_gap=cg, centroid_gap_lo=cg_lo, centroid_gap_hi=cg_hi, probe_bal_acc=ba)
    row['probe_bal_acc_lo'], row['probe_bal_acc_hi'] = _ci(bb)
    row['pair_dist'], (row['pair_dist_lo'], row['pair_dist_hi']) = ps['pair'], _ci(ps['b_pair'])
    row['within_dist'], (row['within_dist_lo'], row['within_dist_hi']) = ps['within'], _ci(ps['b_within'])
    row['pair_ratio'], (row['pair_ratio_lo'], row['pair_ratio_hi']) = ps['ratio'], _ci(ps['b_ratio'])
    return row


# ------------------------------------------------------------------ loading (load-only)

def _load_w(path):
    with np.load(path, allow_pickle=False) as z:
        W = np.array(z['W'], dtype=np.float64)
    if W.shape != (300, 300) or not np.all(np.isfinite(W)):
        raise SystemExit('ABORT: bad W')
    return W


def _heldout_pairs(lang, root, en_idx, l_idx):
    """Held-out dictionary pairs as index arrays (en, l), both words inside the 20k vocabularies."""
    if lang in ('zh', 'es'):
        rel = 'models/shared3d/gate_20261112/anchors.json' if lang == 'zh' else 'models/es/anchors3d_kaikki_es.json'
        test = json.loads((Path(root) / rel).read_text(encoding='utf-8'))['test']
        pairs = [(a, b) for a, b in test]                         # (l word, en word)
    else:
        import align
        te, _ = align.load_seed_dict(Path(root) / 'data/raw/muse/en-hi.5000-6500.txt', 'en-src', 'devanagari')
        tr, _ = align.load_seed_dict(Path(root) / 'data/raw/muse/hi-en.0-5000.txt', 'src-en', 'devanagari')
        tr_l, tr_e = {a for a, _ in tr}, {b for _, b in tr}
        pairs = [(a, b) for a, b in te if a not in tr_l and b not in tr_e]
    P = sorted({(en_idx[b], l_idx[a]) for a, b in pairs if a in l_idx and b in en_idx})
    return np.asarray(P, np.int64).reshape(-1, 2)


def load_pair(lang, root):
    from gensim.models import KeyedVectors
    cfg = LANGS[lang]
    en = KeyedVectors.load(str(Path(root) / EN_KV), mmap='r')
    kv = KeyedVectors.load(str(Path(root) / cfg['kv']), mmap='r')
    W = _load_w(Path(root) / cfg['W'])
    Xen = unit(np.asarray(en.vectors[:VOCAB_N]))
    Xl = unit(unit(np.asarray(kv.vectors[:VOCAB_N])) @ W)
    en_idx = {w: i for i, w in enumerate(en.index_to_key[:VOCAB_N])}
    l_idx = {w: i for i, w in enumerate(kv.index_to_key[:VOCAB_N])}
    return Xen, Xl, _heldout_pairs(lang, root, en_idx, l_idx)


def enc_main(a):
    """`--space enc`: gate CSV + .provenance.json (+ optional EN-word outlier CSV) + run-dir manifest. Fail closed."""
    raise SystemExit('ABORT: --space enc needs the tiny-encoder track, which is not part of this repository')
    if not a.split or not a.enc_runs:
        raise SystemExit('ABORT: --space enc needs --split and --enc-runs')
    out = Path(a.out or OUTPUTS_EVAL / 'langdiff_enc.csv')
    seeds = tuple(int(s) for s in a.seeds.split(','))
    langs = tuple(a.langs.split(','))
    if any(l not in LANGS for l in langs):
        raise SystemExit('ABORT: unknown pair (French on hold)')
    if a.device.startswith('cuda') and not a.ledger_claim:
        raise SystemExit('ABORT: --device cuda requires --ledger-claim (gpu_ledger)')
    rows, outl, extra = TV.eval_enc(a.split, a.enc_runs, langs=langs, seeds=seeds, device=a.device, smoke=a.smoke,
                                    max_occ=a.typevec_max_occ)
    TV.write_csv(rows, out, TV.COLS)
    TV.assert_en_only(out)
    files = [out]
    if a.outliers_out:
        TV.write_csv(outl, Path(a.outliers_out), ['pair', 'seed', 'rank', 'en_word'])
        TV.assert_en_only(a.outliers_out)
        files.append(Path(a.outliers_out))
    split_p = Path(a.split)
    inputs = [dict(path=str(split_p), sha256=sha256(split_p)),
              dict(path=str(split_p) + '.targets.npz', sha256=sha256(str(split_p) + '.targets.npz'))]
    side = dict(inputs=inputs, eval_script='src/langdiff.py --space enc', argv=sys.argv, interpreter=sys.executable,
                timestamp=datetime.now(timezone.utc).isoformat(),
                extra=dict(note='tiny-encoder gates (pre-registered); numbers and EN words only; ranks within-model only',
                           device=a.device, ledger_claim=a.ledger_claim, sha256_csv=sha256(out), sha256_outliers=sha256(a.outliers_out) if a.outliers_out else None,
                           n_rows=len(rows), **extra), **provstamp.start_stamp())
    for f in files:
        f.with_suffix('.provenance.json').write_text(json.dumps(side, indent=2, default=str))
        TV.assert_en_only(f.with_suffix('.provenance.json'))
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    run = Path(a.run_dir) if a.run_dir else REPO_ROOT / 'runs' / f'eval_{stamp}'
    run.mkdir(parents=True, exist_ok=True)
    (run / 'manifest.json').write_text(json.dumps(dict(schema='eval_run.1', csv=str(out), csv_sha256=sha256(out),
                                                        split_sha256=extra['split_sha256'], checkpoints=extra['checkpoints'],
                                                        argv=sys.argv, created_utc=side['timestamp']), indent=2) + '\n')
    for r in rows:
        print(r['pair'], r['verdict'], r['display'], f"p1_heldout_min={r['p1_heldout_min']:.4f}", f"gap_max={r['gap_max']:.4f}", flush=True)
    print('wrote', out, 'run', run)
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--space', choices=['w2v', 'enc'], default='w2v')
    ap.add_argument('--out', default=None)
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--root', default=str(REPO_ROOT), help='input root holding the pinned files (tests point this at a scratch tree)')
    ap.add_argument('--run-dir', default=None)
    ap.add_argument('--split', default=None, help='[enc] hashed split manifest')
    ap.add_argument('--enc-runs', nargs='+', default=None, help='[enc] training run dirs')
    ap.add_argument('--seeds', default='0,1', help='[enc]')
    ap.add_argument('--langs', default='es,hi,zh', help='[enc]')
    ap.add_argument('--outliers-out', default=None, help='[enc] top-20 held-out outliers, EN word + rank only')
    ap.add_argument('--typevec-max-occ', type=int, default=200, help='[enc] pre-registered 200; other values need --smoke')
    ap.add_argument('--smoke', action='store_true', help='[enc] accept smoke runs/settings; outputs marked smoke')
    ap.add_argument('--device', default='cpu', help='[enc] cpu (default) or cuda (needs --ledger-claim)')
    ap.add_argument('--ledger-claim', default=None, help='[enc] gpu_ledger claim id for --device cuda')
    a = ap.parse_args(argv)
    if a.space == 'enc':
        return enc_main(a)
    if a.out is None:
        a.out = str(OUTPUTS_EVAL / 'langdiff.csv')
    root, out = Path(a.root), Path(a.out)
    shas = verify_inputs(PINS, root)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')
    run = Path(a.run_dir) if a.run_dir else REPO_ROOT / 'runs' / f'langdiff_{stamp}'
    run.mkdir(parents=True, exist_ok=True)
    rows = []
    for lang in LANGS:
        Xen, Xl, P = load_pair(lang, root)
        if len(P) < 50:
            raise SystemExit(f'ABORT: too few held-out pairs for {lang}: {len(P)}')
        r = compute_row(lang, Xen, Xl, P, SEED, a.n_boot)
        r['pca3_sha256'] = shas[LANGS[lang]['pca3']]
        rows.append(r)
        print(lang, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    side = dict(inputs=[dict(path=k, sha256=v) for k, v in shas.items()], eval_script='src/langdiff.py', argv=sys.argv,
                interpreter=sys.executable, timestamp=datetime.now(timezone.utc).isoformat(),
                extra=dict(note='descriptive language-difference statistics, 300-d aligned space; numbers only; not comparable across pairs',
                           n_rows=len(rows), sha256_csv=sha256(out), seed=SEED, n_boot=a.n_boot, vocab_n=VOCAB_N,
                           heldout_pairs={r['pair']: r['n_heldout_pairs'] for r in rows}), **provstamp.start_stamp())
    out.with_suffix('.provenance.json').write_text(json.dumps(side, indent=2, default=str))
    (run / 'manifest.json').write_text(json.dumps(dict(schema='langdiff_run.1', csv=str(out), csv_sha256=sha256(out),
                                                        inputs=shas, argv=sys.argv, created_utc=side['timestamp']), indent=2) + '\n')
    print('wrote', out, 'run', run)


if __name__ == '__main__':
    main()
