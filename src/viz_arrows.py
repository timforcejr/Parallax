"""dev-fitted, language-centred PCA arrows; CPU, offline, read-only inputs."""
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.decomposition import PCA

from paths import REPO_ROOT, OUTPUTS_EVAL

ROOT = REPO_ROOT
FIG = OUTPUTS_EVAL / 'figures/viz_private'
OUT = OUTPUTS_EVAL / 'viz_arrows_readout.csv'
SEED = 20261105
N_PLOT = 100


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def check_quixote_hashes(hashes):
    try:
        pins = json.loads(OUT.with_suffix('.provenance.json').read_text())['extra']
        for path, key in (('data/quixote/ctx_vectors_index.tsv', 'quixote_alignment_sha256'),
                          ('models/align/W_esmod_to_enmod.npz', 'W_sha256')):
            if not pins[key] or hashes[path] != pins[key]:
                raise ValueError(f'input sha mismatch: {path}')
    except (OSError, KeyError, TypeError, json.JSONDecodeError) as exc:
        raise ValueError('missing or invalid Quixote provenance pins') from exc


def fit(dev_src, dev_tgt):
    if min(len(dev_src), len(dev_tgt)) < 2 or dev_src.shape != dev_tgt.shape:
        raise ValueError('invalid dev pairs')
    means = dev_src.mean(axis=0), dev_tgt.mean(axis=0)
    pca = PCA(n_components=2, svd_solver='full').fit(np.vstack((dev_src-means[0], dev_tgt-means[1])))
    return means, pca


def distances(src, tgt, means, pca):
    a, b = src-means[0], tgt-means[1]
    pa, pb = pca.transform(a), pca.transform(b)
    return pa, pb, np.linalg.norm(a-b, axis=1), np.linalg.norm(pa-pb, axis=1)


def check_split(lang, anchors):
    """zh: chapter-disjoint; hi: verse-key-disjoint."""
    dev = [a for a in anchors if a['split'] == 'dev']; test = [a for a in anchors if a['split'] == 'test']
    if not dev or not test or len(dev) + len(test) != len(anchors):
        raise ValueError('invalid split labels')
    if lang == 'zh':
        if {a['chap'] for a in dev} & {a['chap'] for a in test}: raise ValueError('zh chapter split overlap')
    elif {a['key'] for a in dev} & {a['key'] for a in test}:
        raise ValueError('hi verse-key split overlap')
    return 'chapter-level split' if lang == 'zh' else 'verse-level split'


def sample(n):
    return np.sort(np.random.default_rng(SEED).choice(n, min(n, N_PLOT), replace=False))


def rho(a, b):
    return float(spearmanr(a, b).statistic) if len(a) > 2 else float('nan')


def plot(name, src, tgt, full, projected, labels, title, note='', chapters=None):
    import plotly.graph_objects as go
    indices = sample(len(src))
    fig = go.Figure(); ends = []
    # Arrow direction follows PCA; length is rescaled to full-space Euclidean drift.
    for i in indices:
        delta = tgt[i]-src[i]
        norm = np.linalg.norm(delta)
        if norm == 0:
            continue
        end = src[i] + delta * full[i] / norm; ends.append(end)
        fig.add_annotation(x=float(end[0]), y=float(end[1]), ax=float(src[i,0]), ay=float(src[i,1]),
                           xref='x', yref='y', axref='x', ayref='y', showarrow=True,
                           arrowhead=2, arrowsize=0.7, arrowwidth=1, arrowcolor=labels[i][1], opacity=.65)
    fig.add_trace(go.Scatter(x=src[indices,0], y=src[indices,1], mode='markers',
                             marker={'color':[labels[i][1] for i in indices], 'size':5},
                             text=[labels[i][0] for i in indices], hovertemplate='%{text}<extra></extra>'))
    # Limit rule (fixed before plotting): 1st-99th percentile of plotted source and arrow-end coordinates, 5% pad.
    pts = np.vstack([src[indices], np.array(ends)]) if ends else src[indices]
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0); pad = .05*(hi-lo)
    fig.update_xaxes(range=[float(lo[0]-pad[0]), float(hi[0]+pad[0])]); fig.update_yaxes(range=[float(lo[1]-pad[1]), float(hi[1]+pad[1])])
    if chapters:  # colour key: dummy trace carrying a Turbo colourbar, ticks = sorted chapter ids
        n = len(chapters); ticks = sorted({0, n//4, n//2, 3*n//4, n-1})
        fig.add_trace(go.Scatter(x=[None], y=[None], mode='markers', showlegend=False, hoverinfo='skip',
                                 marker={'colorscale':'Turbo','cmin':0,'cmax':n-1,'color':[0],'showscale':True,
                                         'colorbar':{'title':'Quixote chapter (sorted)','tickvals':ticks,'ticktext':[chapters[i] for i in ticks]}}))
    fig.update_layout(showlegend=False, title=title+'<br><sup>Direction: PCA; length: full-space drift (rescaled); points: source. '+note+'</sup>',
                      xaxis_title='PC1 (dev-fit PCA, language-centred)', yaxis_title='PC2 (dev-fit PCA, language-centred)', yaxis_scaleanchor='x')
    fig.write_html(FIG / (name+'.html'), include_plotlyjs=True)


def main():
    import xai_verse_match as X
    import pandas as pd
    from gensim.models import KeyedVectors
    import plotly.colors as colors
    from measure import is_content_link
    inputs = [X.CACHE_DIR/'manifest.json', X.CACHE_DIR/'texts.json', X.CACHE_DIR/'labse_st.npy',
              X.ZH_DIR/'xai_splits.json', X.ZH_DIR/'verse_join_manifest.json', X.HI_DIR/'source_manifest.json',
              X.HI_DIR/'verses.json', X.HI_DIR/'splits.json', ROOT/'data/quixote/ctx_vectors_index.tsv',
              ROOT/'models/align/W_esmod_to_enmod.npz', ROOT/'models/era/esmod/full.kv',
              ROOT/'models/era/esmod/full.kv.vectors.npy', ROOT/'models/era/enmod/full.kv',
              ROOT/'models/era/enmod/full.kv.vectors.npy', ROOT/'data/raw/poc/muse_en-es.txt']
    before = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    check_quixote_hashes(before)
    FIG.mkdir(parents=True, exist_ok=True)
    man = json.loads((X.CACHE_DIR/'manifest.json').read_text())
    if before[str((X.CACHE_DIR/'texts.json').relative_to(ROOT))] != man['texts_sha256'] or before[str((X.CACHE_DIR/'labse_st.npy').relative_to(ROOT))] != man['embedding_sha256']['labse_st.npy']:
        raise ValueError('cache hash mismatch')
    texts = json.loads((X.CACHE_DIR/'texts.json').read_text())
    ix = {t:i for i,t in enumerate(texts)}
    if len(ix) != len(texts): raise ValueError('duplicate cache texts')
    emb = np.load(X.CACHE_DIR/'labse_st.npy', mmap_mode='r')
    if len(emb) != len(texts) or not np.isfinite(emb).all(): raise ValueError('invalid cache')
    rows = []
    for lang in ('zh','hi'):
        anchors = X.load_lang(lang)['anchors']
        split_label = check_split(lang, anchors)
        pairs = {}
        for split in ('dev','test'):
            group = [a for a in anchors if a['split']==split]
            a = np.asarray(emb[[ix[x['en']] for x in group]], dtype=np.float32)
            b = np.asarray(emb[[ix[x['tgt']] for x in group]], dtype=np.float32)
            a /= np.linalg.norm(a, axis=1, keepdims=True).clip(1e-9)
            b /= np.linalg.norm(b, axis=1, keepdims=True).clip(1e-9)
            pairs[split] = (a,b,group)
        means,pca = fit(*pairs['dev'][:2])
        a,b,group = pairs['test']; pa,pb,full,pc = distances(a,b,means,pca)
        r = rho(full,pc)
        rows.append(dict(dataset='bible_'+lang, metric='length_spearman', chapter='', split=split_label, n=len(full), value=r))
        plot('bible_'+lang,pa,pb,full,pc,[(x['key'],'#2878b5') for x in group], 'Bible EN → '+lang+' | '+split_label+('' if lang=='hi' else ''),
             note=f'Illustrative only: PCA length vs full-space drift rho={r:.2f}, weak.')
    del emb
    index = pd.read_csv(inputs[8], sep='\t')
    if set(index['split']) - {'dev','test'} or set(index[index.split=='dev'].chapter) & set(index[index.split=='test'].chapter): raise ValueError('invalid Quixote chapter split')
    index = index[index.eflomal.astype(str).str.lower().eq('true') & (index.chapter != 'II_045')].copy()
    index = index[[is_content_link(str(es).lower(),str(en).lower()) for es,en in zip(index.es_word,index.en_word)]].copy()
    es = KeyedVectors.load(str(inputs[10]), mmap='r'); en = KeyedVectors.load(str(inputs[12]), mmap='r')
    index['es_word'] = index.es_word.str.lower(); index['en_word'] = index.en_word.str.lower()
    index = index[[s in es.key_to_index and t in en.key_to_index for s,t in zip(index.es_word,index.en_word)]].copy()
    W = np.load(inputs[9], allow_pickle=False)['W']
    if W.shape != (es.vector_size,en.vector_size) or not np.allclose(W.T @ W,np.eye(W.shape[1]),atol=1e-4): raise ValueError('invalid W')
    pairs = {}
    for split in ('dev','test'):
        d = index[index.split==split]
        a = np.array([es.get_vector(w, norm=True) for w in d.es_word]) @ W
        b = np.array([en.get_vector(w, norm=True) for w in d.en_word])
        pairs[split] = (a,b,d)
    means,pca = fit(*pairs['dev'][:2]); a,b,d = pairs['test']
    pa,pb,full,pc = distances(a,b,means,pca)
    rows.append(dict(dataset='quixote_A',metric='length_spearman',chapter='',split='test',n=len(full),value=rho(full,pc)))
    freq = np.log1p(np.minimum(d.es_freq.to_numpy(),d.en_freq.to_numpy()))
    fr = rho(full,freq)
    rows.append(dict(dataset='quixote_A',metric='frequency_spearman',chapter='',split='test',n=len(full),value=fr))
    for chapter, ids in d.groupby('chapter').indices.items():
        rows.append(dict(dataset='quixote_A',metric='mean_drift',chapter=chapter,split='test',n=len(ids),value=float(full[ids].mean())))
    chapters = sorted(d.chapter.unique(), key=lambda c: (len(c.split('_')[0]), c)); palette = colors.sample_colorscale('Turbo', np.linspace(0,1,len(chapters)).tolist())
    cmap = dict(zip(chapters,palette))
    plot('quixote_A',pa,pb,full,pc,[(c,cmap[c]) for c in d.chapter], 'Quixote ES → EN | variant A, chapter colour; provisional G-C2',
         note=f'Illustrative only: drift correlates with word frequency (rho={fr:.2f}, confound).', chapters=chapters)
    after = {str(p.relative_to(ROOT)): sha(p) for p in inputs}
    if before != after: raise RuntimeError('input changed during run')
    with OUT.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=['dataset','metric','chapter','split','n','value']); writer.writeheader(); writer.writerows(rows)
    git = lambda *args: subprocess.run(['git',*args],cwd=ROOT,text=True,capture_output=True,check=True).stdout.strip()
    def rec(p): return {'path':str(p.relative_to(ROOT)), 'mtime':p.stat().st_mtime, 'sha256':before[str(p.relative_to(ROOT))]}
    prov = {'embeddings':[rec(inputs[i]) for i in (2,10,11,12,13)], 'inputs':[rec(p) for p in inputs],
            'corpus_roots':['data/bible/zh_bible_v1','data/bible/hi_full_v1','data/quixote'],
            'split':'frozen dev/test; zh chapter-level, hi verse-level, Quixote chapter-level; fit dev, evaluate test',
            'seed_dictionary':str(inputs[14].relative_to(ROOT)), 'git_hash':git('rev-parse','HEAD'),
            'git_dirty':bool(git('status','--porcelain')), 'eval_script':'src/viz_arrows.py', 'argv':sys.argv,
            'interpreter':sys.executable, 'timestamp':datetime.now(timezone.utc).isoformat(),
            'gensim_version':__import__('gensim').__version__, 'faiss_version':None,
            'output_sha256':sha(OUT), 'extra':{'variant_tag':'A and LaBSE', 'seed':SEED,'n_plot':N_PLOT,
            'drift':'Euclidean distance of separately dev-centred unit vectors', 'arrows':'PCA direction scaled to full-space drift; correlation uses unscaled projection',
            'frequency':'Spearman vs log1p(min paired corpus counts)', 'real_bad':'skipped per user', 'axis_limits':'1-99 pct of plotted source+arrow-end coords, 5% pad', 'colour':'Bible single colour; Quixote Turbo by sorted chapter, with colourbar key', 'status':'illustrative only (weak PCA-length rho; Quixote drift-vs-frequency confound)', 'quixote_alignment_sha256':before['data/quixote/ctx_vectors_index.tsv'], 'W_sha256':before['models/align/W_esmod_to_enmod.npz']}}
    OUT.with_suffix('.provenance.json').write_text(json.dumps(prov,indent=2)+'\n')
    manifest = {'outputs':{p.name:sha(p) for p in [OUT,OUT.with_suffix('.provenance.json'),*sorted(FIG.glob('*.html'))]},'inputs':before,'seed':SEED}
    (FIG/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    for row in rows:
        if row['metric'] != 'mean_drift': print(row,flush=True)

if __name__ == '__main__': main()
