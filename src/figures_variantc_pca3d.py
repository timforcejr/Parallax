"""3D PCA of linked ES/EN pairs in the Variant C space (pre-aligned fastText top-200k).
Pattern of notebooks/poc_drift_pca3d.ipynb. CPU only. Writes <out>.html + <out>.provenance.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure  # noqa: E402
from paths import OUTPUTS_EVAL, REPO_ROOT  # noqa: E402

N_SHOW = 15
MIN_LINKS = 3  # pair must be linked at least this often to be scored/plotted


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def build_pairs(es_sp, en_sp, links, min_links=MIN_LINKS):
    """Unique in-vocab (es,en) pairs with link counts and cosine; returns (all_pairs, scored)."""
    cnt = Counter((es, en) for _, _, es, en in links)
    inv = [(p, c) for p, c in cnt.items() if p[0] in es_sp and p[1] in en_sp]
    scored = [(p, c) for p, c in inv if c >= min_links]
    if not scored:
        return len(cnt), len(inv), [], np.zeros((0, 0)), np.zeros((0, 0))
    S = es_sp.unit_rows([es_sp.key_to_index[p[0]] for p, _ in scored])
    E = en_sp.unit_rows([en_sp.key_to_index[p[1]] for p, _ in scored])
    return len(cnt), len(inv), scored, S, E


def make_fig(scored, S, E, n_show=N_SHOW):
    import plotly.graph_objects as go
    from sklearn.decomposition import PCA
    cos = np.einsum("ij,ij->i", S, E)
    pca = PCA(n_components=3, random_state=0).fit(np.vstack([S, E]))
    Ps, Pe = pca.transform(S), pca.transform(E)
    es = [p[0] for p, _ in scored]; en = [p[1] for p, _ in scored]; n = [c for _, c in scored]
    hover = lambda ix: [f"<b>{es[i]} - {en[i]}</b><br>cos {cos[i]:.3f}<br>links {n[i]}" for i in ix]
    allix = np.arange(len(es))
    fig = go.Figure()
    for nm, P, sym, w in (("Spanish", Ps, "diamond", es), ("English", Pe, "circle", en)):
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", name=f"{nm}: all linked pairs",
                                   marker=dict(size=2, symbol=sym, color=cos, colorscale="RdYlGn", opacity=.3,
                                               cmin=float(np.quantile(cos, .02)), cmax=float(np.quantile(cos, .98))),
                                   text=hover(allix), hoverinfo="text"))
    order = np.argsort(-cos)
    for label, ix, color in ((f"Agree (top {n_show} cos)", order[:n_show], "#1a9850"),
                             (f"Outliers (bottom {n_show} cos)", order[-n_show:], "#d73027")):
        xs, ys, zs = [], [], []
        for i in ix:
            xs += [Ps[i, 0], Pe[i, 0], None]; ys += [Ps[i, 1], Pe[i, 1], None]; zs += [Ps[i, 2], Pe[i, 2], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", line=dict(color=color, width=5),
                                   name=label, legendgroup=label, hoverinfo="skip"))
        for P, w, sym in ((Ps, es, "diamond"), (Pe, en, "circle")):
            fig.add_trace(go.Scatter3d(x=P[ix, 0], y=P[ix, 1], z=P[ix, 2], mode="markers+text", text=[w[i] for i in ix],
                                       marker=dict(size=5, symbol=sym, color=color), legendgroup=label,
                                       showlegend=False, hovertext=hover(ix), hoverinfo="text"))
    fig.update_layout(title="Variant C (aligned fastText top-200k): linked ES/EN pairs, joint PCA (3D)",
                      height=800, scene=dict(xaxis_title="PC1", yaxis_title="PC2", zaxis_title="PC3"),
                      margin=dict(l=0, r=0, t=50, b=0), legend=dict(x=0, y=1))
    return fig, pca, cos


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default=str(OUTPUTS_EVAL / "figures" / "variantC_quixote_pca3d.html"))
    ap.add_argument("--src-vec", default=str(measure.VEC_DIR / "wiki.es.align.top200k.vec"))
    ap.add_argument("--tgt-vec", default=str(measure.VEC_DIR / "wiki.en.align.top200k.vec"))
    ap.add_argument("--limit", type=int, default=200_000)
    ap.add_argument("--wa-dir", default=str(measure.WA_DIR))
    ap.add_argument("--min-links", type=int, default=MIN_LINKS)
    a = ap.parse_args(argv)
    out = Path(a.out)
    if out.name == "era_quixote_pca3d.html" or out.exists():
        raise SystemExit(f"ABORT: refusing to overwrite {out} (new filenames only)")
    out.parent.mkdir(parents=True, exist_ok=True)
    wa = Path(a.wa_dir)
    links, info = measure.load_links("eflomal", wa_dir=wa)
    es_sp = measure.load_vec_space(Path(a.src_vec), "es", a.limit)
    en_sp = measure.load_vec_space(Path(a.tgt_vec), "en", a.limit)
    n_types, n_inv, scored, S, E = build_pairs(es_sp, en_sp, links, a.min_links)
    if not scored:
        raise SystemExit("ABORT: no scored pairs")
    fig, pca, cos = make_fig(scored, S, E)
    fig.write_html(out, include_plotlyjs=True)
    r = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit(f"ABORT: git rev-parse failed ({r.stderr.strip()}); refusing to write sidecar without git hash")
    git = r.stdout.strip()
    prov = dict(
        script="src/figures_variantc_pca3d.py", directive="", created=datetime.now(timezone.utc).isoformat(),
        git_hash=git, space="variantC", corpus="Wikipedia (Facebook fastText aligned vectors; corpus not local)",
        vec_files={measure._rel(a.src_vec): sha(a.src_vec), measure._rel(a.tgt_vec): sha(a.tgt_vec)}, vec_limit=a.limit,
        links=dict(tag="eflomal (primary, GDFA)", manifest=measure._rel(wa / "manifest.json"),
                   manifest_sha256=sha(wa / "manifest.json"), n_content_links=info["n_content_links"],
                   excluded_chapters=sorted(measure.EXCLUDE_CHAPTERS)),
        pairs=dict(n_unique_content_pairs=n_types, n_unique_in_vocab_pairs=n_inv, min_links=a.min_links,
                   n_plotted_pairs=len(scored), mean_cos=float(cos.mean())),
        pca_explained_variance=[float(x) for x in pca.explained_variance_ratio_],
        threads_cap=os.environ.get("OMP_NUM_THREADS"), output=measure._rel(out), output_sha256=sha(out))
    Path(str(out)[:-5] + ".provenance.json").write_text(json.dumps(prov, indent=2))
    print(json.dumps(prov["pairs"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
