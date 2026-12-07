"""fixed-sample Bible neighbourhood RSA and classical MDS, CPU only.

Run `static` with NLP, then `render` with NLPctx. All plots and intermediates
are private; the aggregate CSV contains no verse text or per-verse scores.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, spearmanr
from scipy.spatial import procrustes

from paths import REPO_ROOT, OUTPUTS_EVAL

FIG = OUTPUTS_EVAL / 'figures/viz_private'
OUT = OUTPUTS_EVAL / 'viz_rsa_readout.csv'
SEED = 54
PERMUTATIONS = 9999
LANGS = ('en', 'zh', 'hi')

def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''): h.update(b)
    return h.hexdigest()

def record(path):
    p = Path(path)
    return {'path': str(p.relative_to(REPO_ROOT)), 'mtime': p.stat().st_mtime, 'sha256': digest(p)}

def cosine(v):
    v = np.asarray(v, float)
    norms = np.linalg.norm(v, axis=1)
    if v.ndim != 2 or not np.isfinite(v).all() or np.any(norms == 0): raise ValueError('invalid vectors')
    u = v / norms[:, None]
    return np.clip(u @ u.T, -1, 1)

def upper(a): return a[np.triu_indices_from(a, 1)]

def partial_rho(a, b, lengths_a, lengths_b):
    # Control each matrix's pairwise absolute log-character-length difference.
    x, y = rankdata(upper(a)), rankdata(upper(b))
    controls = []
    for lengths in (lengths_a, lengths_b):
        l = np.log(np.asarray(lengths, float))
        controls.append(rankdata(upper(np.abs(l[:, None] - l[None, :]))))
    design = np.column_stack([np.ones(len(x)), *controls])
    xr = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    yr = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    return float(np.corrcoef(xr, yr)[0, 1])

def rank_matrix(a):
    """Scale rule (fixed before plotting): percentile rank of each off-diagonal
    similarity within its own matrix, in [0,1]; diagonal is blank (NaN)."""
    n = len(a); r = rankdata(upper(a)); r = (r - 1) / (len(r) - 1)
    m = np.full((n, n), np.nan); ix = np.triu_indices(n, 1)
    m[ix] = r; m[(ix[1], ix[0])] = r
    return m

def length_sim_rho(a, lengths):
    l = np.log(np.asarray(lengths, float))
    return float(spearmanr(upper(a), upper(np.abs(l[:, None] - l[None, :]))).statistic)

def p_report(p, permutations=PERMUTATIONS):
    return f'<={1 / (permutations + 1):.0e}'.replace('e-0', 'e-') if p <= 1 / (permutations + 1) + 1e-12 else f'{p:.4f}'

def rsa(a, b, seed=SEED, permutations=PERMUTATIONS):
    x, y = upper(a), upper(b)
    rho = float(spearmanr(x, y).statistic)
    rng = np.random.default_rng(seed)
    # Permuting labels preserves the ranks, including ties.
    xr = rankdata(x); xr = (xr - xr.mean()) / np.linalg.norm(xr - xr.mean())
    yr = rankdata(y); yr = (yr - yr.mean()) / np.linalg.norm(yr - yr.mean())
    ranked = np.zeros_like(b, dtype=float); ix = np.triu_indices_from(b, 1)
    ranked[ix] = yr; ranked[(ix[1], ix[0])] = yr
    null = np.empty(permutations)
    for i in range(permutations):
        p = rng.permutation(len(a))
        null[i] = xr @ ranked[p[ix[0]], p[ix[1]]]
    return rho, float((1 + np.sum(null >= rho)) / (permutations + 1)), null

def classical_mds(sim):
    # Euclidean chord distance between unit vectors, not 1-cosine as a distance.
    n = len(sim); d2 = np.maximum(0, 2 - 2 * sim)
    j = np.eye(n) - np.ones((n, n)) / n
    gram = -0.5 * j @ d2 @ j
    vals, vecs = np.linalg.eigh(gram); order = np.argsort(vals)[::-1][:2]
    return vecs[:, order] * np.sqrt(np.maximum(vals[order], 0))

def sample():
    import xai_verse_match as x
    hi = {a['key']: a for a in x.load_lang('hi')['anchors'] if a['split'] == 'test'}
    zh = {a['key']: a for a in x.load_lang('zh')['anchors'] if a['split'] == 'test'}
    keys = sorted(hi.keys() & zh.keys())
    if len(keys) < 30: raise ValueError('fewer than 30 shared test verses')
    keys = [keys[i] for i in sorted(np.random.default_rng(SEED).choice(len(keys), 30, replace=False))]
    # Use the same English edition across all languages, with no silent mismatches.
    if any(hi[k]['en'] != zh[k]['en'] for k in keys): raise ValueError('English verse mismatch between corpora')
    return keys, {'en': [hi[k]['en'] for k in keys], 'zh': [zh[k]['tgt'] for k in keys], 'hi': [hi[k]['tgt'] for k in keys]}

def static_paths():
    return [REPO_ROOT / p for p in ('models/era/enmod/full.kv', 'models/zh/zhmod/full.kv', 'models/hi/himod/full.kv')]

def source_hashes():
    paths = static_paths()
    paths += [Path(str(p) + '.vectors.npy') for p in paths if Path(str(p) + '.vectors.npy').exists()]
    return {str(p.relative_to(REPO_ROOT)): digest(p) for p in paths}

def check_static_sources(z):
    live = source_hashes()
    try:
        if 'source_sha256_json' in z:
            expected = json.loads(str(z['source_sha256_json'].item()))
        else:
            manifest = json.loads((FIG / 'manifest.json').read_text())
            pins = [r['sha256'] for r in manifest['outputs']
                    if r['path'] == 'outputs/eval/figures/viz_private/static.npz']
            if len(pins) != 1 or digest(FIG / 'static.npz') != pins[0]:
                raise ValueError('static npz sha mismatch or missing manifest entry')
            records = json.loads(OUT.with_suffix('.provenance.json').read_text())['embeddings']
            expected = {r['path']: r['sha256'] for r in records if r['path'] in live or r['path'].endswith(('.kv', '.kv.vectors.npy'))}
        if not isinstance(expected, dict) or expected != live or len(expected) < 3:
            raise ValueError('static source kv sha mismatch')
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('missing or invalid static source pins') from exc


def static():
    from align import load_kv
    import zh_gates as g
    from zh_static_verse import verse_vec
    import re
    keys, texts = sample()
    g.check_jieba_version()
    specs = {'en': (g.EN_KV, g.en_tokens), 'zh': (g.ZH_DIR / 'full.kv', g.zh_tokens),
             'hi': (REPO_ROOT / 'models/hi/himod/full.kv', lambda s: re.findall(r'[\w\u0900-\u097f]+', s.lower()))}
    source_sha = source_hashes()
    arrays = {}
    for lang, (path, tokenize) in specs.items():
        kv = load_kv(path)
        values = [verse_vec(t, tokenize, kv) for t in texts[lang]]
        if any(v is None for v in values): raise ValueError(f'static {lang}: sampled verse without in-vocabulary vector')
        arrays[lang] = np.stack(values)
        del kv
    if source_hashes() != source_sha: raise ValueError('static sources changed during computation')
    FIG.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FIG / 'static.npz', keys=np.array(keys), source_sha256_json=np.array(json.dumps(source_sha, sort_keys=True)), **arrays)

def render():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import xai_verse_match as x
    keys, texts = sample()
    cache_dir = x.CACHE_DIR
    cm = json.loads((cache_dir / 'manifest.json').read_text())
    tp = cache_dir / 'texts.json'
    if digest(tp) != cm['texts_sha256']: raise ValueError('cache texts hash mismatch')
    idx = {t: i for i, t in enumerate(json.loads(tp.read_text()))}
    arrays = {}
    with np.load(FIG / 'static.npz', allow_pickle=False) as z:
        check_static_sources(z)
        if list(z['keys']) != keys: raise ValueError('static sample mismatch')
        arrays['static'] = {lg: z[lg] for lg in LANGS}
    for model in ('labse_st', 'xlmr_L10'):
        p = cache_dir / (model + '.npy')
        if digest(p) != cm['embedding_sha256'][p.name]: raise ValueError(f'cache hash mismatch: {p}')
        emb = np.load(p, mmap_mode='r')
        arrays[model] = {lg: np.asarray(emb[[idx[t] for t in texts[lg]]], dtype=float) for lg in LANGS}
    rows = []
    for model, vs in arrays.items():
        sims = {lg: cosine(vs[lg]) for lg in LANGS}
        for target in ('zh', 'hi'):
            a, b = sims['en'], sims[target]
            rho, p, null = rsa(a, b)
            partial = partial_rho(a, b, [len(t) for t in texts['en']], [len(t) for t in texts[target]])
            m1, m2, disparity = procrustes(classical_mds(a), classical_mds(b))
            len_en = [len(t) for t in texts['en']]; len_tg = [len(t) for t in texts[target]]
            rows.append({'model': model, 'pair': 'en-' + target, 'n_verses': 30, 'rsa_rho': rho, 'permutation_p_greater': p_report(p),
                         'permutations': PERMUTATIONS, 'null_95th': np.quantile(null, .95), 'partial_rho_length': partial,
                         'rho_lendiff_vs_sim_en': length_sim_rho(a, len_en), 'rho_lendiff_vs_sim_target': length_sim_rho(b, len_tg),
                         'procrustes_disparity': disparity, 'seed': SEED, 'split': 'shared test',
                         'note': ('Hindi frozen track; ' if target == 'hi' else '') + 'length confound: |log length diff| correlates negatively with similarity (see rho_lendiff_vs_sim_*); partial_rho_length is the length-controlled value'})
            fig, axes = plt.subplots(1, 4, figsize=(16, 4), constrained_layout=True)
            ra, rb = rank_matrix(a), rank_matrix(b)
            panels = ((ra, 'EN similarity rank', 0, 1, 'viridis', 'percentile rank of cosine'), (rb, target.upper() + ' similarity rank', 0, 1, 'viridis', 'percentile rank of cosine'),
                      (ra - rb, 'rank difference EN − ' + target.upper(), -1, 1, 'RdBu_r', 'rank difference'))
            for ax, (mat, title, lo, hi_, cmap, lab) in zip(axes[:3], panels):
                im = ax.imshow(mat, vmin=lo, vmax=hi_, cmap=cmap); ax.set_title(title, fontsize=9)
                ax.set_xlabel('verse index (sorted by key)'); ax.set_ylabel('verse index (sorted by key)')
                fig.colorbar(im, ax=ax, fraction=.046, label=lab)
            ax = axes[3]
            ax.scatter(m1[:, 0], m1[:, 1], label='EN', s=15); ax.scatter(m2[:, 0], m2[:, 1], label=target.upper(), s=15)
            for u, v in zip(m1, m2): ax.plot([u[0], v[0]], [u[1], v[1]], color='gray', alpha=.4, linewidth=.6)
            ax.set_xlabel('MDS dim 1'); ax.set_ylabel('MDS dim 2'); ax.set_aspect('equal'); ax.set_title(f'MDS overlay; disparity {disparity:.3f}'); ax.legend()
            pr = p_report(p); ptxt = pr if pr.startswith('<') else '= ' + pr
            fig.suptitle(f'{model} EN–{target.upper()} | RSA ρ={rho:.3f}, p {ptxt}' + (' | Hindi frozen track' if target == 'hi' else ''))
            fig.savefig(FIG / f'{model}_{target}.png', dpi=150); plt.close(fig)
    with OUT.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    paths = [cache_dir / 'manifest.json', tp, cache_dir / 'labse_st.npy', cache_dir / 'xlmr_L10.npy',
             REPO_ROOT / 'models/era/enmod/full.kv', REPO_ROOT / 'models/zh/zhmod/full.kv', REPO_ROOT / 'models/hi/himod/full.kv']
    # Gensim may store vectors separately from the metadata file.
    paths += [Path(str(p) + '.vectors.npy') for p in paths[-3:] if Path(str(p) + '.vectors.npy').exists()]
    corpus = [x.HI_DIR / 'source_manifest.json', x.HI_DIR / 'verses.json', x.HI_DIR / 'splits.json', x.ZH_DIR / 'verse_join_manifest.json', x.ZH_DIR / 'verse_join.json', x.ZH_SPLIT_PATH]
    def git(*args): return subprocess.run(['git', *args], cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
    from importlib.metadata import version, PackageNotFoundError
    def package_version(name):
        try: return version(name)
        except PackageNotFoundError: return 'not installed'
    prov = {'gensim_version': package_version('gensim'), 'faiss_version': package_version('faiss-cpu'), 'embeddings': [record(p) for p in paths], 'corpus_roots': [record(p) for p in corpus], 'seed_dictionary': 'none; within-language cosine',
            'git_hash': git('rev-parse', 'HEAD'), 'git_dirty': bool(git('status', '--porcelain')), 'eval_script': 'src/viz_rsa.py',
            'argv': sys.argv, 'interpreter': sys.executable, 'timestamp': datetime.now(timezone.utc).isoformat(), 'output_sha256': digest(OUT),
            'extra': {'variant_tag': 'within-language static and contextual; not A/B/C', 'seed': SEED, 'sample': '30 common test verses', 'length_control': 'ranked pairwise absolute log character-length differences in both languages', 'permutation': 'one-sided, verse-label permutation', 'real_bad_overlays': 'skipped by request', 'scale_rule': 'heatmaps show within-matrix percentile rank of off-diagonal cosine on fixed [0,1]; difference on fixed [-1,1]; same for every model', 'p_floor': 'p reported as <=1e-4 = 1/(9999+1) floor', 'xlmr_length_confound': 'XLM-R L10: rho(|log len diff|, similarity) about -0.685 (EN); length-controlled rho 0.87->0.81 (zh), 0.82->0.75 (hi); LaBSE and static shifts are small'}}
    OUT.with_suffix('.provenance.json').write_text(json.dumps(prov, indent=2) + '\n')
    manifest = {'schema': 'viz_rsa.1', 'inputs': prov['embeddings'] + prov['corpus_roots'], 'outputs': [record(OUT), record(OUT.with_suffix('.provenance.json')), record(FIG / 'static.npz')] + [record(p) for p in sorted(FIG.glob('*.png'))], 'seed': SEED}
    (FIG / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    for row in rows: print(row, flush=True)

def main():
    p = argparse.ArgumentParser(); p.add_argument('stage', choices=['static', 'render']); args = p.parse_args()
    {'static': static, 'render': render}[args.stage]()

if __name__ == '__main__': main()
