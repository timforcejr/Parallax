"""static word-level drift, layers 1-2, on Quixote word links.

For every content link (ES token i -> EN translator token j; 's accented
function-word filter applied on top of 's ASCII stoplists):

  L1  cos_translator = cos(W.es, en_translator)
      cos_dict       = cos(W.es, en_dict)   en_dict = first MUSE es->en entry (file order)
                                            whose EN word is in the target vocabulary
      drift          = cos_dict - cos_translator
  L2  jaccard10      = Jaccard@k between the EN neighbours of W.es and of en_translator
                       (top-k over the target's `--pool` most frequent words; the link's
                       own en_translator is excluded from both lists, so a perfect map
                       is not penalised for retrieving the translator's word itself)

Aggregates: overall, overall restricted to ES words NOT among W's Procrustes training
anchors (cos_dict is fitted for those), ES log-frequency quintiles (es_freq_q1 = rarest;
frequency = the ES word's token count in the link set, defined for every link so
per-bin coverage is meaningful), and per chapter (second CSV). 95% percentile bootstrap
CIs over links; seed SD = SD of the statistic across every bootNN replicate pair
(ESmod bootK + ENmod bootK, W refitted in memory on MUSE by the protocol; nothing
is written to models/). Null: EN word permuted across covered links within quintiles
of the EN word's log corpus frequency (target-model counts; rank proxy for .vec),
`--perms` times, on the primary (full) space; one-sided p = (1+#{null>=obs})/(1+P).

Spaces (--space): esmod_enmod = models/era/{esmod,enmod}/{full,bootNN}.kv with
models/align/W_esmod_to_enmod.npz for `full` (read-only); variantC = Facebook
wiki.{es,en}.align.vec.

Labels: drift is descriptive and PROVISIONAL. Artifact compat (rule 4):
new file; reads existing embeddings/W/links unchanged, writes only outputs/eval/.

Run (Runner): "$NLP_PYTHON" -u src/measure.py --space esmod_enmod [--chapters I_001]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import provstamp  # noqa: E402 

provstamp.register(__file__)
from paths import DATA_QUIXOTE, DATA_RAW, MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

ERA_DIR = MODELS / "era"
W_PATH = MODELS / "align" / "W_esmod_to_enmod.npz"
MUSE_DICT = DATA_RAW / "poc" / "muse_en-es.txt"  # "<en> <es>" per line (align.MUSE_DICT)
WA_DIR = DATA_QUIXOTE / "word_align"
WA_MANIFEST = WA_DIR / "manifest.json"
VEC_DIR = DATA_RAW / "fasttext_aligned"
EXCLUDE_CHAPTERS = {"II_045"}  # confound (quixote_wordalign.EXCLUDE_CHAPTERS)
STATS = ("cos_translator", "cos_dict", "drift", "jaccard10")
N_BINS = 5
LABEL = "PROVISIONAL"
POS_CONTROL = ("caballero", "knight")


# ---------------------------------------------------------------- spaces


@dataclass
class Space:
    """Minimal kv-like space: rows in frequency order, raw vectors (unit-normed on use).
    `key_to_index`/`vectors` make it usable by align.fit_pair/freq_split."""
    name: str
    index_to_key: list
    key_to_index: dict
    vectors: np.ndarray
    counts: np.ndarray | None = None
    source: str = ""

    def __contains__(self, w) -> bool:
        return w in self.key_to_index

    def unit_rows(self, idx) -> np.ndarray:
        M = np.asarray(self.vectors[np.asarray(idx, dtype=np.int64)], dtype=np.float32)
        return M / (np.linalg.norm(M, axis=1, keepdims=True) + 1e-9)

    def log_freq(self, idx: np.ndarray) -> np.ndarray:
        idx = np.asarray(idx, dtype=np.int64)
        if self.counts is not None:
            return np.log(np.asarray(self.counts, dtype=np.float64)[idx] + 1.0)
        return -np.log(idx + 1.0)  # Zipf rank proxy (.vec files are frequency-sorted)


def space_from_kv(kv, name: str, source: str = "") -> Space:
    counts = None
    if "count" in getattr(kv, "expandos", {}):
        counts = np.asarray(kv.expandos["count"])
    return Space(name, list(kv.index_to_key), dict(kv.key_to_index), kv.vectors, counts, source)


def load_kv_space(path: Path, name: str) -> Space:
    from gensim.models import KeyedVectors
    return space_from_kv(KeyedVectors.load(str(path), mmap="r"), name, _rel(path))


def load_vec_space(path: Path, name: str, limit: int) -> Space:
    """Variant C adapter: first `limit` rows of a .vec, keys lower-cased (first, i.e. most
    frequent, occurrence kept on collisions) like align.load_vec_normalised."""
    from gensim.models import KeyedVectors
    raw = KeyedVectors.load_word2vec_format(str(path), binary=False, limit=limit)
    keys, idx, seen = [], [], set()
    for i, k in enumerate(raw.index_to_key):
        nk = k.lower()
        if nk in seen:
            continue
        seen.add(nk)
        keys.append(nk)
        idx.append(i)
    vecs = np.asarray(raw.vectors[idx], dtype=np.float32)
    return Space(name, keys, {k: i for i, k in enumerate(keys)}, vecs, None, _rel(path))


def fit_w_dict(src: Space, tgt: Space, muse: list, n_train: int = 5000, n_test: int = 1500):
    """Refit W in memory exactly as align.cmd_crosslingual does (train split only)."""
    from align import fit_pair, freq_split
    usable = [(a, b) for a, b in muse if a in src.key_to_index and b in tgt.key_to_index]
    train_w, _ = freq_split(src, usable, n_train, n_test)
    W, n = fit_pair(src, tgt, [(a, b) for a, b in usable if a in train_w])
    return W, train_w, n


# ---------------------------------------------------------------- links


def load_muse(path: Path = MUSE_DICT) -> list[tuple[str, str]]:
    pairs = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) == 2:
            pairs.append((t[1].lower(), t[0].lower()))  # (es, en), file order kept
    return pairs


def dict_top(muse: list[tuple[str, str]], tgt: Space) -> dict[str, str]:
    """ES word -> first MUSE EN entry (file order) present in the target vocabulary."""
    top: dict[str, str] = {}
    for es, en in muse:
        if es not in top and en in tgt.key_to_index:
            top[es] = en
    return top


def is_content_link(es: str, en: str) -> bool:
    from ctx_quixote_drift import FUNCTION_ES
    from quixote_wordalign import is_content
    return is_content(es, "es") and is_content(en, "en") and es.lower() not in FUNCTION_ES


def load_links(aligner: str = "eflomal", chapters=None, wa_dir: Path = WA_DIR):
    """links -> list of (chapter, row, es_lower, en_lower) content links + counts."""
    tok_dir = Path(wa_dir) / "tokens"
    keys = sorted(p.stem for p in tok_dir.glob("*.json"))
    if chapters:
        missing = sorted(set(chapters) - set(keys))
        if missing:
            raise SystemExit(f"ABORT: chapters not in {tok_dir}: {missing}")
        keys = [k for k in keys if k in set(chapters)]
    out, n_total = [], 0
    for ch in keys:
        if ch in EXCLUDE_CHAPTERS:
            continue
        rows = json.loads((tok_dir / f"{ch}.json").read_text(encoding="utf-8"))
        for rec in json.loads((Path(wa_dir) / f"{ch}.{aligner}.json").read_text()):
            r = rows[rec["row"]]  # link-file "row" = position in the token file
            for i, j in rec["links"]:
                n_total += 1
                es, en = r["es_tok"][i]["lower"], r["en_tok"][j]["lower"]
                if is_content_link(es, en):
                    out.append((ch, rec["row"], es, en))
    return out, dict(n_links_total=n_total, n_content_links=len(out), chapters=keys)


# ---------------------------------------------------------------- core


def topk_pool(Q: np.ndarray, P: np.ndarray, k: int, chunk: int = 1024) -> np.ndarray:
    """Indices of the k most cosine-similar pool rows per query (unit inputs), sorted."""
    k = min(k, len(P))
    out = np.empty((len(Q), k), dtype=np.int64)
    for s in range(0, len(Q), chunk):
        S = Q[s:s + chunk] @ P.T
        part = np.argpartition(-S, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1, kind="stable")
        out[s:s + chunk] = np.take_along_axis(part, order, axis=1)
    return out


def drop_word(N: np.ndarray, word_idx: np.ndarray, k: int) -> np.ndarray:
    """First k neighbours per row after removing `word_idx` (-1 = nothing to remove)."""
    mask = N == np.asarray(word_idx)[:, None]
    order = np.argsort(mask, axis=1, kind="stable")  # masked entry moves to the end
    return np.take_along_axis(N, order, axis=1)[:, :k]


def jaccard_rows(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    inter = (A[:, :, None] == B[:, None, :]).sum(axis=(1, 2))
    return inter / (A.shape[1] + B.shape[1] - inter)


@dataclass
class LinkStats:
    covered: np.ndarray      # bool per link: ES in src vocab and EN in tgt vocab
    has_dict: np.ndarray     # bool per link: covered and a dict EN word exists
    values: dict             # stat -> float array per link (NaN where undefined)
    es_u: np.ndarray         # per covered link: index into unique-ES arrays
    en_u: np.ndarray         # per covered link: index into unique-EN arrays
    Q: np.ndarray            # unique ES mapped vectors (unit)
    E: np.ndarray            # unique EN vectors (unit)
    NQ: np.ndarray           # unique ES neighbours (k+1)
    NE: np.ndarray           # unique EN neighbours (k+1)
    en_pool: np.ndarray      # unique EN pool index (-1 if outside pool)
    en_logfreq: np.ndarray   # unique EN log corpus frequency
    cos_d_cov: np.ndarray    # per covered link: cos_dict (NaN if no dict)


def link_stats(src: Space, tgt: Space, W, links, top: dict, k: int = 10,
               pool_n: int = 50_000) -> LinkStats:
    n = len(links)
    es_w = [l[2] for l in links]
    en_w = [l[3] for l in links]
    covered = np.array([a in src.key_to_index and b in tgt.key_to_index
                        for a, b in zip(es_w, en_w)], dtype=bool)
    cov_idx = np.flatnonzero(covered)
    ues = sorted({es_w[i] for i in cov_idx})
    uen = sorted({en_w[i] for i in cov_idx})
    es_pos = {w: i for i, w in enumerate(ues)}
    en_pos = {w: i for i, w in enumerate(uen)}
    es_u = np.array([es_pos[es_w[i]] for i in cov_idx], dtype=np.int64)
    en_u = np.array([en_pos[en_w[i]] for i in cov_idx], dtype=np.int64)
    d = src.vectors.shape[1]
    Q = src.unit_rows([src.key_to_index[w] for w in ues]) if ues else np.zeros((0, d), np.float32)
    if W is not None and len(Q):
        Q = Q @ np.asarray(W, dtype=np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    en_idx = np.array([tgt.key_to_index[w] for w in uen], dtype=np.int64)
    E = tgt.unit_rows(en_idx) if len(uen) else np.zeros((0, d), np.float32)
    pool_n = min(pool_n, len(tgt.index_to_key))
    P = tgt.unit_rows(np.arange(pool_n))
    NQ = topk_pool(Q, P, k + 1) if len(Q) else np.zeros((0, k + 1), np.int64)
    NE = topk_pool(E, P, k + 1) if len(E) else np.zeros((0, k + 1), np.int64)
    en_pool = np.where(en_idx < pool_n, en_idx, -1)
    # dict cosine per unique ES word
    cos_d_u = np.full(len(ues), np.nan)
    with_d = [i for i, w in enumerate(ues) if w in top]
    if with_d:
        D = tgt.unit_rows([tgt.key_to_index[top[ues[i]]] for i in with_d])
        cos_d_u[with_d] = np.sum(Q[with_d] * D, axis=1)
    cos_t = np.sum(Q[es_u] * E[en_u], axis=1) if len(cov_idx) else np.zeros(0)
    jac = jaccard_rows(drop_word(NQ[es_u], en_pool[en_u], k),
                       drop_word(NE[en_u], en_pool[en_u], k)) if len(cov_idx) else np.zeros(0)
    vals = {s: np.full(n, np.nan) for s in STATS}
    vals["cos_translator"][cov_idx] = cos_t
    vals["cos_dict"][cov_idx] = cos_d_u[es_u]
    vals["drift"][cov_idx] = cos_d_u[es_u] - cos_t
    vals["jaccard10"][cov_idx] = jac
    has_dict = ~np.isnan(vals["cos_dict"])
    return LinkStats(covered, has_dict, vals, es_u, en_u, Q, E, NQ, NE, en_pool,
                     tgt.log_freq(en_idx) if len(uen) else np.zeros(0), cos_d_u[es_u])


def quantile_bins(x: np.ndarray, n_bins: int = N_BINS) -> np.ndarray:
    """0..n_bins-1 by empirical quantile edges of x (ties stay in one bin)."""
    if len(x) == 0:
        return np.zeros(0, dtype=np.int64)
    edges = np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])
    return np.searchsorted(edges, x, side="right").astype(np.int64)


def permute_within(groups: np.ndarray, values: np.ndarray, rng) -> np.ndarray:
    out = values.copy()
    for g in np.unique(groups):
        idx = np.flatnonzero(groups == g)
        out[idx] = values[rng.permutation(idx)]
    return out


def null_stats(ls: LinkStats, k: int, perms: int, rng, group_cov: dict | None = None):
    """Permute the EN word across covered links within EN log-frequency quintiles.
    Returns {stat: (perms) overall null means} and, per `group_cov` name -> group ids
    over covered links, {name: {stat: (perms, n_groups)}}."""
    en_bin = quantile_bins(ls.en_logfreq[ls.en_u]) if len(ls.en_u) else np.zeros(0, np.int64)
    has_d = ~np.isnan(ls.cos_d_cov)
    out = {s: np.full(perms, np.nan) for s in ("cos_translator", "drift", "jaccard10")}
    grp = {name: {s: [] for s in out} for name in (group_cov or {})}
    NQ = ls.NQ[ls.es_u]
    Qe = ls.Q[ls.es_u]
    for p in range(perms):
        en_p = permute_within(en_bin, ls.en_u, rng)
        cos = np.sum(Qe * ls.E[en_p], axis=1)
        jac = jaccard_rows(drop_word(NQ, ls.en_pool[en_p], k),
                           drop_word(ls.NE[en_p], ls.en_pool[en_p], k))
        dr = ls.cos_d_cov - cos
        per = {"cos_translator": cos, "drift": dr, "jaccard10": jac}
        for s, v in per.items():
            out[s][p] = _nanmean(v[has_d] if s == "drift" else v)
        for name, g in (group_cov or {}).items():
            for s, v in per.items():
                ok = has_d if s == "drift" else np.ones(len(v), bool)
                ng = int(g.max()) + 1 if len(g) else 0
                cnt = np.bincount(g[ok], minlength=ng)
                with np.errstate(invalid="ignore", divide="ignore"):
                    grp[name][s].append(np.bincount(g[ok], weights=v[ok], minlength=ng) / cnt)
    return out, {n: {s: np.array(v) for s, v in d.items()} for n, d in grp.items()}, en_bin


def boot_ci(x: np.ndarray, rng, B: int = 1000, chunk: int = 50) -> tuple[float, float]:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return math.nan, math.nan
    means = []
    for s in range(0, B, chunk):
        means.append(x[rng.integers(0, len(x), (min(chunk, B - s), len(x)))].mean(axis=1))
    lo, hi = np.percentile(np.concatenate(means), [2.5, 97.5])
    return float(lo), float(hi)


def p_one_sided(obs: float, null: np.ndarray) -> float:
    null = null[~np.isnan(null)]
    return float((1 + np.sum(null >= obs)) / (1 + len(null))) if len(null) else math.nan


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    m = ~(np.isnan(a) | np.isnan(b))
    if m.sum() <= 2 or np.ptp(a[m]) == 0 or np.ptp(b[m]) == 0:
        return math.nan
    return float(spearmanr(a[m], b[m]).statistic)


def _nanmean(x) -> float:
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    return float(x.mean()) if len(x) else math.nan


# ---------------------------------------------------------------- driver


def measure(primary: tuple, replicates: list, links: list, link_info: dict, muse: list,
            k: int = 10, pool_n: int = 50_000, boot: int = 1000, perms: int = 1000,
            seed: int = 20261027, w_train: set | None = None, log=print) -> dict:
    """primary/replicates: (tag, src Space, tgt Space, W). Returns rows + summary."""
    rng = np.random.default_rng(seed)
    tag, src, tgt, W = primary
    ls = link_stats(src, tgt, W, links, dict_top(muse, tgt), k, pool_n)
    n = len(links)
    chapters = np.array([l[0] for l in links])
    es_w = np.array([l[2] for l in links], dtype=object)
    # ES frequency in the link set (defined for every link -> per-bin coverage)
    uniq, inv, cnt = np.unique(es_w.astype(str), return_inverse=True, return_counts=True)
    es_lf = np.log(cnt[inv].astype(np.float64)) if n else np.zeros(0)
    es_bin = quantile_bins(es_lf)
    heldout = np.array([w not in (w_train or set()) for w in es_w], dtype=bool)
    scopes = {"overall": np.ones(n, bool)}
    if w_train is not None:
        scopes["overall_w_heldout"] = heldout
    for b in range(N_BINS):
        scopes[f"es_freq_q{b + 1}"] = es_bin == b
    log(f"[measure] {tag}: {n} content links, coverage {ls.covered.mean() if n else 0:.3f}")

    # seed replicates: per-scope and per-chapter means
    ch_keys = sorted(set(chapters.tolist()))
    rep_scope = {sc: {s: [] for s in STATS} for sc in scopes}
    rep_ch = {c: {s: [] for s in STATS} for c in ch_keys}
    for rtag, rsrc, rtgt, rW in replicates:
        t0 = time.time()
        rl = link_stats(rsrc, rtgt, rW, links, dict_top(muse, rtgt), k, pool_n)
        for sc, m in scopes.items():
            for s in STATS:
                rep_scope[sc][s].append(_nanmean(rl.values[s][m]))
        for c in ch_keys:
            m = chapters == c
            for s in STATS:
                rep_ch[c][s].append(_nanmean(rl.values[s][m]))
        log(f"[measure] replicate {rtag}: coverage {rl.covered.mean():.3f}, mean cos_t "
            f"{_nanmean(rl.values['cos_translator']):.4f} ({time.time() - t0:.0f}s)")

    def seed_sd(v):
        v = np.asarray(v, dtype=np.float64)
        v = v[~np.isnan(v)]
        return float(v.std(ddof=1)) if len(v) >= 2 else math.nan

    # null on the primary space
    cov_idx = np.flatnonzero(ls.covered)
    groups = {"es_bin": es_bin[cov_idx]}
    if w_train is not None:
        groups["heldout"] = heldout[cov_idx].astype(np.int64)  # 1 = held out
    ch_id = {c: i for i, c in enumerate(ch_keys)}
    groups["chapter"] = np.array([ch_id[c] for c in chapters[cov_idx]], dtype=np.int64)
    t0 = time.time()
    null, null_g, _ = null_stats(ls, k, perms, rng, groups) if len(cov_idx) else ({}, {}, None)
    log(f"[measure] null: {perms} perms in {time.time() - t0:.0f}s")

    def null_for(sc, s):
        if s not in null:
            return None
        if sc == "overall":
            return null[s]
        if sc == "overall_w_heldout":
            return null_g["heldout"][s][:, 1] if null_g["heldout"][s].shape[1] > 1 else None
        b = int(sc.rsplit("q", 1)[1]) - 1
        arr = null_g["es_bin"][s]
        return arr[:, b] if arr.shape[1] > b else None

    rows = []
    for sc, m in scopes.items():
        n_sc = int(m.sum())
        n_cov = int((m & ls.covered).sum())
        for s in STATS:
            v = ls.values[s][m]
            obs = _nanmean(v)
            lo, hi = boot_ci(v, rng, boot)
            nl = null_for(sc, s)
            rows.append(dict(scope=sc, stat=s, n_links_content=n_sc, n_covered=n_cov,
                             coverage=round(n_cov / n_sc, 4) if n_sc else math.nan,
                             n_stat=int(np.sum(~np.isnan(v))), mean=obs, ci_lo=lo, ci_hi=hi,
                             seed_sd=seed_sd(rep_scope[sc][s]), seed_n=len(replicates),
                             null_mean=_nanmean(nl) if nl is not None else math.nan,
                             null_p_one_sided=(p_one_sided(obs, nl) if nl is not None and
                                               s in ("cos_translator", "jaccard10") else math.nan),
                             label=LABEL))
    ch_rows = []
    nch = null_g.get("chapter", {}).get("cos_translator")
    for c in ch_keys:
        m = chapters == c
        n_sc, n_cov = int(m.sum()), int((m & ls.covered).sum())
        r = dict(chapter=c, n_links_content=n_sc, n_covered=n_cov,
                 coverage=round(n_cov / n_sc, 4) if n_sc else math.nan)
        for s in STATS:
            v = ls.values[s][m]
            lo, hi = boot_ci(v, rng, boot)
            r.update({f"{s}_mean": _nanmean(v), f"{s}_ci_lo": lo, f"{s}_ci_hi": hi,
                      f"{s}_seed_sd": seed_sd(rep_ch[c][s])})
        r["null_cos_translator_mean"] = (_nanmean(nch[:, ch_id[c]])
                                         if nch is not None and nch.shape[1] > ch_id[c] else math.nan)
        r["label"] = LABEL
        ch_rows.append(r)

    # contract evaluation
    ov = {r["stat"]: r for r in rows if r["scope"] == "overall"}
    cov_all = ov["cos_translator"]["coverage"]
    ct = ov["cos_translator"]
    drift = ov["drift"]
    en_lf_link = np.full(n, np.nan)
    en_lf_link[cov_idx] = ls.en_logfreq[ls.en_u]
    es_corpus_lf = np.full(n, np.nan)
    in_src = np.array([w in src.key_to_index for w in es_w], dtype=bool)
    if in_src.any():
        es_corpus_lf[in_src] = src.log_freq([src.key_to_index[w] for w in es_w[in_src]])
    rho = dict(es_linkset_logfreq=spearman(ls.values["drift"], es_lf),
               es_corpus_logfreq=spearman(ls.values["drift"], es_corpus_lf),
               en_corpus_logfreq=spearman(ls.values["drift"], en_lf_link))
    bins_ok = [r["scope"] for r in rows if r["scope"].startswith("es_freq_q")
               and r["stat"] == "drift" and r["coverage"] >= 0.70]
    pc = positive_control(src, tgt, W, dict_top(muse, tgt), links)
    summary = dict(
        tag=tag, link_info=link_info, k=k, pool=pool_n, boot=boot, perms=perms, seed=seed,
        coverage=cov_all, positive_control=pc,
        bar=dict(rule="mean cos_translator > freq-matched permutation null, one-sided p<0.01",
                 obs=ct["mean"], null_mean=ct["null_mean"], p=ct["null_p_one_sided"],
                 passed=bool(ct["null_p_one_sided"] < 0.01 and ct["mean"] > ct["null_mean"])),
        if_regress=dict(coverage_lt_0_70=bool(cov_all < 0.70),
                        seed_sd_gt_abs_mean_drift=bool(drift["seed_sd"] > abs(drift["mean"]))
                        if not math.isnan(drift["seed_sd"]) else None,
                        bins_with_coverage_ge_0_70=bins_ok),
        if_confound=dict(spearman_drift_vs_logfreq=rho,
                         triggered=bool(any(abs(v) > 0.5 for v in rho.values()
                                            if not math.isnan(v)))),
        label=LABEL)
    return dict(rows=rows, chapter_rows=ch_rows, summary=summary)


def positive_control(src: Space, tgt: Space, W, top: dict, links, pair=POS_CONTROL) -> dict:
    es, en = pair
    out = dict(pair=f"{es}->{en}", n_links=sum(1 for l in links if l[2] == es and l[3] == en),
               dict_top=top.get(es))
    if es not in src.key_to_index or en not in tgt.key_to_index:
        return dict(out, in_vocab=False)
    q = src.unit_rows([src.key_to_index[es]])
    if W is not None:
        q = q @ np.asarray(W, dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
    ct = float((q @ tgt.unit_rows([tgt.key_to_index[en]]).T)[0, 0])
    cd = float((q @ tgt.unit_rows([tgt.key_to_index[top[es]]]).T)[0, 0]) if es in top else math.nan
    return dict(out, in_vocab=True, cos_translator=ct, cos_dict=cd,
                equal=bool(top.get(es) == en and abs(ct - cd) < 1e-6))


# ---------------------------------------------------------------- io


def _rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def sha256_file(p: Path) -> str | None:
    p = Path(p)
    return hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None


def write_csv(path: Path, rows: list[dict]) -> None:
    ensure_dir(path.parent)
    cols = list(dict.fromkeys(c for r in rows for c in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def _embedding_records(prov: dict) -> list[dict]:
    """Rule-5 embeddings[{path,mtime,sha256}] from prov['models'] (full + replicates);
    an explicit prov['embeddings'] wins. Sidecar-only; no effect on any number."""
    if prov.get("embeddings"):
        return prov["embeddings"]
    from align import embedding_records
    m = prov.get("models") or {}
    paths = list(m.get("full") or []) + [p for pr in (m.get("replicates") or []) for p in pr]
    return embedding_records(paths)


def write_sidecar(path: Path, rows: list[dict], prov: dict) -> Path:
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,  # noqa: E731
                                    text=True).stdout.strip()
    try:
        import gensim
        gv = gensim.__version__
    except ImportError:
        gv = None
    side = dict(prov, embeddings=_embedding_records(prov), n_rows=len(rows), sha256_csv=sha256_file(path),
                git_hash=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain")),
                eval_script=_rel(Path(__file__)), argv=sys.argv, interpreter=sys.executable,
                numpy_version=np.__version__, gensim_version=gv,
                timestamp=datetime.now(timezone.utc).isoformat(), **provstamp.start_stamp())
    out = path.with_suffix(".provenance.json")
    out.write_text(json.dumps(side, indent=2, default=float), encoding="utf-8")
    return out


def write_outputs(res: dict, out: Path, prov: dict) -> tuple[Path, Path]:
    out = Path(out)
    ch_out = out.with_name(out.stem + "_chapters.csv")
    write_csv(out, res["rows"])
    write_csv(ch_out, res["chapter_rows"])
    prov = dict(prov, summary=res["summary"])
    write_sidecar(out, res["rows"], dict(prov, table="aggregate", sibling=_rel(ch_out)))
    write_sidecar(ch_out, res["chapter_rows"], dict(prov, table="per_chapter", sibling=_rel(out)))
    return out, ch_out


def _corpus_of(meta: Path) -> str | None:
    try:
        return _rel(json.loads(meta.read_text())["corpus"])
    except (OSError, KeyError, ValueError):
        return None


def build_spaces(args, muse):
    if args.space == "variantC":
        src = load_vec_space(Path(args.src_vec), "wiki.es.align", args.vec_limit)
        tgt = load_vec_space(Path(args.tgt_vec), "wiki.en.align", args.vec_limit)
        prov = dict(space="variantC", models=dict(full=[src.source, tgt.source]),
                    corpus=["Wikipedia (Facebook fastText aligned vectors; corpus not local)"],
                    rotation="identity (pre-aligned)", seed_replicates=[])
        return ("full", src, tgt, None), [], None, prov
    es_dir, en_dir = ERA_DIR / "esmod", ERA_DIR / "enmod"
    src = load_kv_space(es_dir / "full.kv", "esmod/full")
    tgt = load_kv_space(en_dir / "full.kv", "enmod/full")
    W = np.load(W_PATH, allow_pickle=False)["W"]
    from align import freq_split
    usable = [(a, b) for a, b in muse if a in src.key_to_index and b in tgt.key_to_index]
    w_train, _ = freq_split(src, usable, 5000, 1500)
    tags = sorted({p.stem for p in es_dir.glob("boot*.kv")} & {p.stem for p in en_dir.glob("boot*.kv")})
    if args.max_replicates is not None:
        tags = tags[:args.max_replicates]
    reps = []
    for t in tags:  # loaded lazily-ish: mmap kv, W refit in memory, never saved
        rs = load_kv_space(es_dir / f"{t}.kv", f"esmod/{t}")
        rt = load_kv_space(en_dir / f"{t}.kv", f"enmod/{t}")
        rW, _, _ = fit_w_dict(rs, rt, muse)
        reps.append((t, rs, rt, rW))
    prov = dict(space="esmod_enmod",
                models=dict(full=[_rel(es_dir / "full.kv"), _rel(en_dir / "full.kv")],
                            replicates=[[_rel(es_dir / f"{t}.kv"), _rel(en_dir / f"{t}.kv")]
                                        for t in tags]),
                corpus=[c for c in (_corpus_of(es_dir / "full.meta.json"),
                                    _corpus_of(en_dir / "full.meta.json")) if c],
                rotation=dict(full=_rel(W_PATH), sha256=sha256_file(W_PATH),
                              replicates="W refit in memory per bootNN pair (align.fit_pair on "
                                         "the freq_split train words, 5000/1500); not saved"),
                seed_replicates=tags, w_train_words=len(w_train))
    return ("full", src, tgt, W), reps, w_train, prov


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", choices=("esmod_enmod", "variantC"), default="esmod_enmod")
    ap.add_argument("--aligner", choices=("eflomal", "simalign"), default="eflomal")
    ap.add_argument("--chapters", nargs="*", help="restrict to these chapters (sanity probe: I_001)")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--pool", type=int, default=50_000, help="EN neighbour pool (top-N by freq)")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--perms", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--max-replicates", type=int, default=None)
    ap.add_argument("--src-vec", default=str(VEC_DIR / "wiki.es.align.top200k.vec"))
    ap.add_argument("--tgt-vec", default=str(VEC_DIR / "wiki.en.align.top200k.vec"))
    ap.add_argument("--vec-limit", type=int, default=200_000)
    ap.add_argument("--out", help="aggregate CSV path (per-chapter CSV gets _chapters suffix)")
    args = ap.parse_args(argv)

    t0 = time.time()
    muse = load_muse()
    links, info = load_links(args.aligner, args.chapters)
    if not links:
        raise SystemExit("ABORT: no content links")
    primary, reps, w_train, prov = build_spaces(args, muse)
    res = measure(primary, reps, links, info, muse, args.k, args.pool, args.boot, args.perms,
                  args.seed, w_train)
    default = f"measure_static_{args.space}" + ("" if args.aligner == "eflomal" else f"_{args.aligner}")
    if args.chapters:
        default += "_probe_" + "_".join(args.chapters)
    out = Path(args.out) if args.out else OUTPUTS_EVAL / f"{default}.csv"
    out = out if out.is_absolute() else REPO_ROOT / out
    prov.update(directive="",
                links=dict(tag=f"{args.aligner}" + (" (primary, GDFA)" if args.aligner == "eflomal"
                                                         else " (secondary, circular)"),
                           manifest=_rel(WA_MANIFEST), manifest_sha256=sha256_file(WA_MANIFEST),
                           content_filter="quixote_wordalign.is_content (es,en) + "
                                          "ctx_quixote_drift.FUNCTION_ES",
                           excluded_chapters=sorted(EXCLUDE_CHAPTERS)),
                seed_dictionary=dict(path=_rel(MUSE_DICT), sha256=sha256_file(MUSE_DICT),
                                     dict_top="first MUSE es->en entry (file order) in target vocab"),
                seconds=round(time.time() - t0, 1))
    a, b = write_outputs(res, out, prov)
    s = res["summary"]
    print(f"[measure] coverage {s['coverage']:.3f}; bar passed={s['bar']['passed']} "
          f"(obs {s['bar']['obs']:.4f} vs null {s['bar']['null_mean']:.4f}, p={s['bar']['p']:.4g}); "
          f"positive control {s['positive_control']}", flush=True)
    print(f"[measure] wrote {_rel(a)} + {_rel(b)} (+ .provenance.json) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
