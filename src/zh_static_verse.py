"""zh static-embedding verse-match scores (notebook 16 zh static panel).

Static verse vector = mean of in-vocab word vectors. zh side: preprocess_zh tokenisation
(zh_gates.zh_tokens), ZHmod vectors, mapped to ENmod by the zh_gates `align` Procrustes
(MUSE zh-en.0-5000, train pairs sharing a test key dropped); EN side: ENmod. Same 
frozen test split, same four negatives, chapter bootstrap. Verses with no in-vocab token
get NaN and are dropped per row. Run in the NLP env:
    python -u src/zh_static_verse.py
Writes outputs/eval/zh_static_verse_auc.csv (+ .provenance.json).
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUTPUTS_EVAL, REPO_ROOT  # noqa: E402
import zh_gates as G  # noqa: E402
import xai_verse_match as X  # noqa: E402

OUT = OUTPUTS_EVAL / "zh_static_verse_auc.csv"
VARIANT = "static_zhmod_mean"


def verse_vec(text, tok, kv, W=None):
    """Unit mean vector of in-vocab tokens (optionally mapped by W); None if none in vocab."""
    ws = [w for w in tok(text) if w in kv.key_to_index]
    if not ws:
        return None
    v = np.mean([kv[w] for w in ws], axis=0).astype(np.float32)
    if W is not None:
        v = v @ W
    n = np.linalg.norm(v)
    return v / n if n > 0 else None


def static_scores(anchors, negs, f_en, f_zh):
    """Per-anchor cosines (NaN if either side has no in-vocab token)."""
    n = len(anchors)
    good = np.full(n, np.nan)
    neg = {t: np.full(n, np.nan) for t in X.NEG_TYPES}
    for i, a in enumerate(anchors):
        e = f_en(a["en"])
        z = f_zh(a["tgt"])
        if e is None or z is None:
            continue
        good[i] = e @ z
        for t in X.NEG_TYPES:
            txt = negs[i][t][1]
            x = f_zh(txt) if txt else None
            if x is not None:
                neg[t][i] = e @ x
    return good, neg


def rows_from_scores(anchors, good, neg, split="test", B=1000, variant=VARIANT):
    chaps = np.array([a["chap"] for a in anchors])
    sel = np.array([a["split"] == split for a in anchors])
    rows = []
    for t in X.NEG_TYPES:
        ok = sel & ~np.isnan(good) & ~np.isnan(neg[t])
        r = X.chapter_bootstrap(good[ok], neg[t][ok], chaps[ok], B=B)
        rows.append(dict(lang="zh", variant=variant, split=split, neg_type=t, n_dropped_no_vocab=int((sel).sum() - ok.sum()), **r))
    return rows


def main() -> int:
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    from align import load_kv, fit_pair
    jv = G.check_jieba_version()
    hashes = G.verify_muse(G.MUSE_DIR, [G.MUSE_TRAIN, G.MUSE_TEST])
    tr, _ = G.load_muse_zh(G.MUSE_DIR / G.MUSE_TRAIN)
    te, _ = G.load_muse_zh(G.MUSE_DIR / G.MUSE_TEST)
    test_keys = {k for k, _ in te}
    tr = [(k, v) for k, v in tr if k not in test_keys]   # same leak drop as zh_gates.csls_p1
    zkv, ekv = load_kv(G.ZH_DIR / "full.kv"), load_kv(G.EN_KV)
    W, n_pairs = fit_pair(zkv, ekv, tr)
    d = X.load_lang("zh")
    negs = X.make_negatives(d["anchors"], d["pool"], "zh")
    cache: dict = {}

    def memo(side, kv, tok, M):
        def f(t):
            if (side, t) not in cache:
                cache[(side, t)] = verse_vec(t, tok, kv, M)
            return cache[(side, t)]
        return f
    good, neg = static_scores(d["anchors"], negs, memo("en", ekv, G.en_tokens, None),
                              memo("zh", zkv, G.zh_tokens, W))
    rows = rows_from_scores(d["anchors"], good, neg, "test", a.B)
    out = Path(a.out)
    pd.DataFrame(rows).to_csv(out, index=False)
    # per-verse test scores (ids + numbers only, no verse text)
    sc = out.with_name("zh_static_verse_scores.csv")
    A = d["anchors"]
    pd.DataFrame([dict(lang="zh", variant=VARIANT, key=x["key"], chapter=x["chap"], good=good[i],
                       **{t: neg[t][i] for t in X.NEG_TYPES}) for i, x in enumerate(A) if x["split"] == "test"]).to_csv(sc, index=False)

    def git(*c):
        return subprocess.run(["git", *c], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    for p in (out, sc):
        prov = {"embeddings": G.emb_records([G.ZH_DIR / "full.kv", G.EN_KV]),
                "corpus_roots": ["data/bible/zh_bible_v1/verse_join.json (local, CUV)", "data/bible/zh_bible_v1/xai_splits.json"],
                "seed_dictionary": [str(G.MUSE_DIR / G.MUSE_TRAIN)], "git_hash": git("rev-parse", "HEAD"),
                "git_dirty": bool(git("status", "--porcelain", "--", "src")), "eval_script": "src/zh_static_verse.py",
                "argv": sys.argv, "interpreter": sys.executable, "output_sha256": G.sha256_file(p),
                "extra": {"variant_tag": "zh static verse-match (A-zh Procrustes ZHmod->ENmod, same map as zh_gates align)",
                          "n_procrustes_pairs": n_pairs, "muse_sha256": hashes, "jieba_version": jv,
                          "zh_splits_sha256": G.sha256_file(X.ZH_SPLIT_PATH),
                          "bootstrap": {"B": a.B, "unit": "chapter", "seed": 0}, "split": "test only",
                          "n_no_vocab_dropped_anchors_test": int(sum(r["n_dropped_no_vocab"] for r in rows))}}
        p.with_suffix(".provenance.json").write_text(json.dumps(prov, indent=2, default=str) + "\n")
    print(pd.DataFrame(rows)[["neg_type", "n", "auc", "auc_lo", "auc_hi", "win"]].round(4).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
