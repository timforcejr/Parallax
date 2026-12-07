"""layer-3 affect axes (NRC VAD) projected on Quixote word links.

Axes: one ridge-regression axis per dimension d in (valence, arousal, dominance), fitted on
unit-normed EN target vectors -> NRC-VAD v1 EN score (0..1). Word split: 80/20 over the
sorted NRC EN word list with a fixed seed (same split for every space/replicate; vocab
intersected afterwards); ridge alpha picked by 5-fold CV on the train words only.
Validity (sanity probe, --axes-only): EN held-out Spearman rho(pred, lexicon) per d (bar
>= 0.50); ES-side rho = projection of W.es (ESmod words mapped into EN) vs the NRC-ES
score (EN rating carried by the Google-Translate ES word; averaged over EN sources),
reported on all ES entries and on the stricter `heldout` subset whose EN sources are all
in the axis test split (bar >= 0.40, evaluated on `heldout`; untranslated es==en entries
excluded).

Per content link: affect_shift_d = proj_d(en_translator) - proj_d(W.es). Aggregated
overall / ES link-set log-frequency quintiles / per chapter with 95% bootstrap CIs; seed
SD across bootNN replicates (axes refitted per replicate EN space, W refitted in memory as
in measure.py). Confound: Spearman(shift_d, log-freq) and the top-50 |shift| links with
NRC-ES artefact flags in the sidecar summary.

Contract labels follow Lexicon: NRC VAD v1 (directive
default, PLAN §9.4; batch item b may amend), data/raw/nrc_vad/manifest.json.

Artifact compat (rule 4): new module; imports src/measure.py unchanged (spaces, links,
bootstrap, IO), reads embeddings/W/links read-only, writes only outputs/eval/.

Run (Runner): "$NLP_PYTHON" -u src/measure_affect.py --space esmod_enmod --axes-only   # probe
              "$NLP_PYTHON" -u src/measure_affect.py --space esmod_enmod               # full
If-confound tables (<stem>_confound.csv, <stem>_confound_top50.csv) are written by every full
run and logged; for an existing run, re-derive them from its sidecar (no re-projection):
              "$NLP_PYTHON" -u src/measure_affect.py --confound-from outputs/eval/measure_affect_vad.provenance.json
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import measure as M  # noqa: E402
from paths import DATA_RAW, OUTPUTS_EVAL, REPO_ROOT  # noqa: E402

NRC_DIR = DATA_RAW / "nrc_vad"
NRC_EN = NRC_DIR / "NRC-VAD-Lexicon.txt"
NRC_ES = NRC_DIR / "Spanish-NRC-VAD-Lexicon.txt"
NRC_MANIFEST = NRC_DIR / "manifest.json"
DIMS = ("valence", "arousal", "dominance")
ALPHAS = (0.01, 0.1, 1.0, 10.0, 100.0)
EN_BAR, ES_BAR = 0.50, 0.40
CONF_RHO = 0.5
TOP_N = 50
SPLIT_SEED = 20261027
LABEL = "PROVISIONAL"
CENTER_TOP = 200_000
PAIRS_FILE = DATA_RAW / "muse" / "es-en.5000-6500.txt"
PAIRS_MIN_COVERED = 1000


# ---------------------------------------------------------------- lexicon


def load_nrc_en(path: Path = NRC_EN) -> dict[str, np.ndarray]:
    """EN word (lower) -> (V, A, D). Multi-word entries skipped; first entry kept."""
    out: dict[str, np.ndarray] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        t = line.rstrip("\n").split("\t")
        if len(t) != 4 or " " in t[0].strip():
            continue
        try:
            v = np.array([float(x) for x in t[1:4]])
        except ValueError:
            continue  # header
        out.setdefault(t[0].strip().lower(), v)
    return out


def load_nrc_es(path: Path = NRC_ES) -> dict[str, dict]:
    """ES word (lower, single token) -> {vad: mean over EN sources, sources: [en...],
    untranslated: every source EN word equals the ES string}."""
    acc: dict[str, list] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        t = line.rstrip("\n").split("\t")
        if len(t) != 5:
            continue
        en, es = t[0].strip().lower(), t[4].strip().lower()
        try:
            v = np.array([float(x) for x in t[1:4]])
        except ValueError:
            continue  # header
        if not es or " " in es or " " in en:
            continue
        acc.setdefault(es, []).append((en, v))
    return {es: dict(vad=np.mean([v for _, v in lst], axis=0), sources=[e for e, _ in lst],
                     untranslated=all(e == es for e, _ in lst)) for es, lst in acc.items()}


def word_split(words, test_frac: float = 0.2, seed: int = SPLIT_SEED) -> tuple[set, set]:
    w = sorted(words)
    perm = np.random.default_rng(seed).permutation(len(w))
    n_test = int(round(test_frac * len(w)))
    test = {w[i] for i in perm[:n_test]}
    return set(w) - test, test


# ---------------------------------------------------------------- axes


def ridge(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float]:
    """Closed-form ridge with unpenalised intercept; y (n) or (n, k)."""
    xm, ym = X.mean(axis=0), y.mean(axis=0)
    Xc = X - xm
    w = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - ym))
    return w, ym - xm @ w


def pick_alpha(X: np.ndarray, Y: np.ndarray, seed: int, folds: int = 5) -> np.ndarray:
    """Per column of Y (n, k): alpha in ALPHAS minimising k-fold CV MSE (one eigh per fold)."""
    fold = np.random.default_rng(seed).permutation(len(Y)) % folds
    sse = np.zeros((len(ALPHAS), Y.shape[1]))
    for f in range(folds):
        tr, te = fold != f, fold == f
        xm, ym = X[tr].mean(axis=0), Y[tr].mean(axis=0)
        Xc = X[tr] - xm
        lam, V = np.linalg.eigh(Xc.T @ Xc)
        XtY = V.T @ (Xc.T @ (Y[tr] - ym))
        for i, a in enumerate(ALPHAS):
            w = V @ (XtY / (lam + a)[:, None])
            sse[i] += np.sum(((X[te] - xm) @ w + ym - Y[te]) ** 2, axis=0)
    return np.array([ALPHAS[i] for i in sse.argmin(axis=0)])


def fit_axes(tgt, lex_en: dict, train: set, test: set, seed: int = SPLIT_SEED) -> dict:
    """Per dimension: axis w (d), bias b, alpha, held-out Spearman/Pearson."""
    tr = sorted(w for w in train if w in tgt.key_to_index)
    te = sorted(w for w in test if w in tgt.key_to_index)
    Xtr = tgt.unit_rows([tgt.key_to_index[w] for w in tr]).astype(np.float64)
    Xte = tgt.unit_rows([tgt.key_to_index[w] for w in te]).astype(np.float64)
    Ytr = np.array([lex_en[w] for w in tr])
    Yte = np.array([lex_en[w] for w in te])
    axes = {}
    alphas = pick_alpha(Xtr, Ytr, seed)
    for j, d in enumerate(DIMS):
        a = float(alphas[j])
        w, b = ridge(Xtr, Ytr[:, j], a)
        b = float(b)
        p = Xte @ w + b
        axes[d] = dict(w=w, b=b, alpha=a, n_train=len(tr), n_test=len(te),
                       rho_en_heldout=M.spearman(p, Yte[:, j]),
                       r_en_heldout=float(np.corrcoef(p, Yte[:, j])[0, 1]) if len(te) > 2 else math.nan)
    return axes


def project(V: np.ndarray, ax: dict) -> np.ndarray:
    return np.asarray(V, np.float64) @ ax["w"] + ax["b"]


def map_unit(src, W, words) -> np.ndarray:
    Q = src.unit_rows([src.key_to_index[w] for w in words])
    if W is not None and len(Q):
        Q = Q @ np.asarray(W, dtype=np.float32)
        Q /= np.linalg.norm(Q, axis=1, keepdims=True) + 1e-9
    return Q


def es_side(src, W, axes: dict, lex_es: dict, test: set) -> dict:
    """Spearman of projected W.es vs NRC-ES per dimension, all / heldout subsets."""
    ok = sorted(w for w, r in lex_es.items() if w in src.key_to_index and not r["untranslated"])
    ho = [w for w in ok if all(s in test for s in lex_es[w]["sources"])]
    out = dict(n_es_lex=len(lex_es), n_es_in_vocab=len(ok), n_es_heldout=len(ho),
               n_untranslated_in_vocab=sum(1 for w, r in lex_es.items()
                                           if w in src.key_to_index and r["untranslated"]))
    Q = map_unit(src, W, ok) if ok else None
    pos = {w: i for i, w in enumerate(ok)}
    hi = np.array([pos[w] for w in ho], dtype=np.int64)
    for j, d in enumerate(DIMS):
        if Q is None:
            out[d] = dict(rho_es_all=math.nan, rho_es_heldout=math.nan)
            continue
        p = project(Q, axes[d])
        y = np.array([lex_es[w]["vad"][j] for w in ok])
        out[d] = dict(rho_es_all=M.spearman(p, y),
                      rho_es_heldout=M.spearman(p[hi], y[hi]) if len(hi) else math.nan)
    return out


def axis_rows(tag: str, axes: dict, es: dict) -> list[dict]:
    rows = []
    for d in DIMS:
        a, e = axes[d], es[d]
        en_ok = bool(a["rho_en_heldout"] >= EN_BAR)
        es_ok = bool(e["rho_es_heldout"] >= ES_BAR)
        rows.append(dict(space=tag, dim=d, alpha=a["alpha"], n_train=a["n_train"],
                         n_test=a["n_test"], rho_en_heldout=a["rho_en_heldout"],
                         r_en_heldout=a["r_en_heldout"], en_bar=EN_BAR, en_usable=en_ok,
                         n_es_in_vocab=es["n_es_in_vocab"], n_es_heldout=es["n_es_heldout"],
                         rho_es_all=e["rho_es_all"], rho_es_heldout=e["rho_es_heldout"],
                         es_bar=ES_BAR, es_crosslingual=bool(en_ok and es_ok),
                         verdict=("usable, cross-lingual" if en_ok and es_ok else
                                  "EN-side only (If-regress)" if en_ok else
                                  "dropped (If-null, rho_en<0.50)"),
                         label=LABEL))
    return rows


# ---------------------------------------------------------------- centering


def centroid(sp, top: int = CENTER_TOP) -> np.ndarray:
    """Mean of the unit-normed top-`top` (frequency-ordered) rows of a space, float64."""
    n = min(top, len(sp.index_to_key))
    return sp.unit_rows(np.arange(n)).astype(np.float64).mean(axis=0)


def centered_space(sp, top: int = CENTER_TOP):
    """Copy of `sp` with every row unit-normed, centroid subtracted, re-normalised."""
    mu = centroid(sp, top)
    U = sp.unit_rows(np.arange(len(sp.index_to_key))).astype(np.float64) - mu
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    return M.Space(sp.name, sp.index_to_key, sp.key_to_index, U.astype(np.float32), sp.counts,
                   sp.source + "|centered")


def offset_vector(src, tgt, W, axes: dict) -> np.ndarray:
    """proj_d(mu_EN) - proj_d(mu_ES mapped by W) per dim on the given (uncentered) axes."""
    mu_es = centroid(src)
    if W is not None:
        mu_es = mu_es @ np.asarray(W, np.float64)
    mu_en = centroid(tgt)
    return np.array([project(mu_en, axes[d]) - project(mu_es, axes[d]) for d in DIMS])


# ---------------------------------------------------------------- pair offset


def load_pairs(path: Path = PAIRS_FILE) -> list[tuple[str, str]]:
    """MUSE '<es> <en>' lines -> [(es, en)], lower-cased, file order, all pairs."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) == 2:
            out.append((t[0].lower(), t[1].lower()))
    return out


def pair_offset_one(src, tgt, W, axes: dict, pairs) -> tuple[np.ndarray, int]:
    """mean over covered pairs of proj_d(EN) - proj_d(W.ES) on the given (uncentered) axes."""
    links = [("pairs", i, es, en) for i, (es, en) in enumerate(pairs)]
    cov, S = link_shifts(src, tgt, W, axes, links)
    n = int(cov.sum())
    return np.array([M._nanmean(S[:, j]) if n else math.nan for j in range(len(DIMS))]), n


def pair_offset(primary: tuple, replicates: list, pairs: list, lex_en: dict, log=print) -> dict:
    """held-out MUSE pair offset per dim (primary; seed SD over replicates)."""
    train, test = word_split(lex_en.keys())
    tag, src, tgt, W = primary
    axes = fit_axes(tgt, lex_en, train, test)
    off, n_cov = pair_offset_one(src, tgt, W, axes, pairs)
    reps = []
    for rtag, rs, rt, rw in replicates:
        o, n = pair_offset_one(rs, rt, rw, fit_axes(rt, lex_en, train, test), pairs)
        reps.append((rtag, o, n))
    sd = [float(np.std([r[1][j] for r in reps], ddof=1)) if len(reps) >= 2 else math.nan
          for j in range(len(DIMS))]
    verdict = {d: ("usable" if axes[d]["rho_en_heldout"] >= EN_BAR else "dropped (rho_en<0.50)")
               for d in DIMS}
    min_cov = min([n_cov] + [r[2] for r in reps])
    rows = [dict(scope="pair_offset", dim=d, mean_shift=float(off[j]), seed_sd=sd[j],
                 seed_n=len(reps), n_pairs=len(pairs), n_covered=n_cov,
                 axis_verdict=verdict[d], label=LABEL) for j, d in enumerate(DIMS)]
    for r in rows:
        log(f"[affect] pair_offset {r['dim']}: {r['mean_shift']:.4f} (seed SD {r['seed_sd']:.4f}, "
            f"n_covered {n_cov}/{len(pairs)})")
    summary = dict(tag=tag, pair_offset={d: float(off[j]) for j, d in enumerate(DIMS)},
                   pair_offset_seed_sd={d: sd[j] for j, d in enumerate(DIMS)},
                   n_pairs=len(pairs), n_covered=n_cov,
                   replicate_n_covered={r[0]: r[2] for r in reps}, min_covered=min_cov,
                   if_confound_no_read=bool(min_cov < PAIRS_MIN_COVERED),
                   axis_verdict=verdict, split_seed=SPLIT_SEED, label=LABEL)
    return dict(rows=rows, summary=summary)


# ---------------------------------------------------------------- links


def link_shifts(src, tgt, W, axes: dict, links) -> tuple[np.ndarray, np.ndarray]:
    """covered mask and (n_links, 3) shift = proj(en_translator) - proj(W.es); NaN uncovered."""
    n = len(links)
    covered = np.array([l[2] in src.key_to_index and l[3] in tgt.key_to_index for l in links],
                       dtype=bool)
    S = np.full((n, len(DIMS)), np.nan)
    ci = np.flatnonzero(covered)
    if not len(ci):
        return covered, S
    ues = sorted({links[i][2] for i in ci})
    uen = sorted({links[i][3] for i in ci})
    Q = map_unit(src, W, ues)
    E = tgt.unit_rows([tgt.key_to_index[w] for w in uen])
    ep, sp = {w: i for i, w in enumerate(uen)}, {w: i for i, w in enumerate(ues)}
    eu = np.array([ep[links[i][3]] for i in ci])
    su = np.array([sp[links[i][2]] for i in ci])
    for j, d in enumerate(DIMS):
        S[ci, j] = project(E, axes[d])[eu] - project(Q, axes[d])[su]
    return covered, S


def measure_affect(primary: tuple, replicates: list, links: list, link_info: dict,
                   lex_en: dict, lex_es: dict, boot: int = 1000, seed: int = 20261027,
                   axes_only: bool = False, log=print, center: bool = False) -> dict:
    """primary/replicates: (tag, src, tgt, W). Returns axis rows (+ link rows unless axes_only).
    center: axes/links use centroid-subtracted spaces; offset rows use uncentered axes."""
    rng = np.random.default_rng(seed)
    train, test = word_split(lex_en.keys())
    tag, src, tgt, W = primary
    t0 = time.time()
    off = off_sd = None
    if center:
        off = offset_vector(src, tgt, W, fit_axes(tgt, lex_en, train, test))
        roffs = [offset_vector(rs, rt, rw, fit_axes(rt, lex_en, train, test))
                 for _, rs, rt, rw in replicates]
        off_sd = [float(np.std([o[j] for o in roffs], ddof=1)) if len(roffs) >= 2 else math.nan
                  for j in range(len(DIMS))]
        src, tgt = centered_space(src), centered_space(tgt)
        replicates = [(t, centered_space(rs), centered_space(rt), rw) for t, rs, rt, rw in replicates]
    axes = fit_axes(tgt, lex_en, train, test)
    es = es_side(src, W, axes, lex_es, test)
    a_rows = axis_rows(tag, axes, es)
    rep_axes = []
    for rtag, rsrc, rtgt, rW in replicates:
        rax = fit_axes(rtgt, lex_en, train, test)
        a_rows += axis_rows(rtag, rax, es_side(rsrc, rW, rax, lex_es, test))
        rep_axes.append((rtag, rsrc, rtgt, rW, rax))
    for r in a_rows[:3]:
        log(f"[affect] {tag} {r['dim']}: rho_en {r['rho_en_heldout']:.3f} rho_es_ho "
            f"{r['rho_es_heldout']:.3f} -> {r['verdict']}")
    log(f"[affect] axes fitted ({len(replicates)} replicates) in {time.time() - t0:.0f}s")
    verdict = {r["dim"]: r["verdict"] for r in a_rows[:3]}
    usable = [d for d in DIMS if verdict[d] != "dropped (If-null, rho_en<0.50)"]
    summary = dict(tag=tag, seed=seed, split_seed=SPLIT_SEED, alphas=list(ALPHAS),
                   axis_verdict=verdict, usable_dims=usable,
                   es_side_counts={k: v for k, v in es.items() if k.startswith("n_")},
                   overall_null=(None if usable else "affect not measurable with static axes"),
                   label=LABEL)
    if center:
        summary.update(centered=True, center_top=CENTER_TOP,
                       offset={d: float(off[j]) for j, d in enumerate(DIMS)},
                       offset_seed_sd={d: off_sd[j] for j, d in enumerate(DIMS)})
    if axes_only:
        return dict(axis_rows=a_rows, summary=summary)

    n = len(links)
    covered, S = link_shifts(src, tgt, W, axes, links)
    chapters = np.array([l[0] for l in links])
    es_w = np.array([l[2] for l in links], dtype=object)
    uniq, inv, cnt = np.unique(es_w.astype(str), return_inverse=True, return_counts=True)
    es_lf = np.log(cnt[inv].astype(np.float64)) if n else np.zeros(0)
    es_bin = M.quantile_bins(es_lf)
    scopes = {"overall": np.ones(n, bool)}
    for b in range(M.N_BINS):
        scopes[f"es_freq_q{b + 1}"] = es_bin == b
    ch_keys = sorted(set(chapters.tolist()))
    rep_sc = {sc: [] for sc in scopes}
    rep_ch = {c: [] for c in ch_keys}
    for rtag, rsrc, rtgt, rW, rax in rep_axes:
        _, RS = link_shifts(rsrc, rtgt, rW, rax, links)
        for sc, m in scopes.items():
            rep_sc[sc].append([M._nanmean(RS[m, j]) for j in range(len(DIMS))])
        for c in ch_keys:
            rep_ch[c].append([M._nanmean(RS[chapters == c, j]) for j in range(len(DIMS))])

    def sd(vals, j):
        v = np.array([x[j] for x in vals], dtype=np.float64)
        v = v[~np.isnan(v)]
        return float(v.std(ddof=1)) if len(v) >= 2 else math.nan

    rows = []
    for sc, m in scopes.items():
        for j, d in enumerate(DIMS):
            v = S[m, j]
            lo, hi = M.boot_ci(v, rng, boot)
            rows.append(dict(scope=sc, dim=d, n_links_content=int(m.sum()),
                             n_covered=int((m & covered).sum()),
                             coverage=round(float((m & covered).sum() / m.sum()), 4) if m.sum() else math.nan,
                             mean_shift=M._nanmean(v), ci_lo=lo, ci_hi=hi,
                             seed_sd=sd(rep_sc[sc], j), seed_n=len(rep_axes),
                             axis_verdict=verdict[d], label=LABEL))
    if center:
        for j, d in enumerate(DIMS):  # offset rows: same columns, scope "offset"
            rows.append(dict(scope="offset", dim=d, mean_shift=float(off[j]), seed_sd=off_sd[j],
                             seed_n=len(rep_axes), axis_verdict=verdict[d], label=LABEL))
    ch_rows = []
    for c in ch_keys:
        m = chapters == c
        r = dict(chapter=c, n_links_content=int(m.sum()), n_covered=int((m & covered).sum()))
        for j, d in enumerate(DIMS):
            lo, hi = M.boot_ci(S[m, j], rng, boot)
            r.update({f"{d}_shift_mean": M._nanmean(S[m, j]), f"{d}_ci_lo": lo,
                      f"{d}_ci_hi": hi, f"{d}_seed_sd": sd(rep_ch[c], j)})
        r["label"] = LABEL
        ch_rows.append(r)

    # If-confound: frequency correlation and NRC-ES artefacts among top-|shift| links
    en_w = [l[3] for l in links]
    en_lf = np.full(n, np.nan)
    es_clf = np.full(n, np.nan)
    ci = np.flatnonzero(covered)
    if len(ci):
        en_lf[ci] = tgt.log_freq([tgt.key_to_index[en_w[i]] for i in ci])
        es_clf[ci] = src.log_freq([src.key_to_index[es_w[i]] for i in ci])
    conf, top = {}, {}
    for j, d in enumerate(DIMS):
        rho = dict(es_linkset_logfreq=M.spearman(S[:, j], es_lf),
                   es_corpus_logfreq=M.spearman(S[:, j], es_clf),
                   en_corpus_logfreq=M.spearman(S[:, j], en_lf))
        order = [i for i in np.argsort(-np.nan_to_num(np.abs(S[:, j]), nan=-1.0)) if covered[i]][:TOP_N]
        lst = []
        seen = set()
        for i in order:
            es_rec = lex_es.get(es_w[i])
            art = bool(es_rec is not None and (es_rec["untranslated"] or es_w[i] in lex_en))
            lst.append(dict(chapter=links[i][0], row=links[i][1], es=es_w[i], en=en_w[i],
                            shift=float(S[i, j]), nrc_es_artefact=art,
                            **({} if center else dict(
                                nrc_es=None if es_rec is None else float(es_rec["vad"][j]),
                                nrc_en=float(lex_en[en_w[i]][j]) if en_w[i] in lex_en else None))))
            seen.add((es_w[i], en_w[i]))
        frac_art = float(np.mean([x["nrc_es_artefact"] for x in lst])) if lst else math.nan
        conf[d] = dict(spearman_shift_vs_logfreq=rho,
                       freq_triggered=bool(any(abs(v) > CONF_RHO for v in rho.values() if not math.isnan(v))),
                       top50_frac_nrc_es_artefact=frac_art,
                       artefact_triggered=bool(frac_art > 0.5) if not math.isnan(frac_art) else False,
                       top50_unique_pairs=len(seen))
        top[d] = lst
    summary.update(link_info=link_info, coverage=float(covered.mean()) if n else math.nan,
                   boot=boot, if_confound=conf,
                   if_confound_triggered=bool(any(conf[d]["freq_triggered"] or conf[d]["artefact_triggered"]
                                                  for d in usable)),
                   top50=top)
    return dict(axis_rows=a_rows, rows=rows, chapter_rows=ch_rows, summary=summary)


# ---------------------------------------------------------------- If-confound tables

FREQ_KEYS = ("es_linkset_logfreq", "es_corpus_logfreq", "en_corpus_logfreq")
BRANCH_HIT = "If-confound: frequency-binned only, artefacts listed"
BRANCH_MISS = "If-confound not triggered"


def artefact_reason(es: str, lex_en: dict, lex_es: dict) -> str:
    """The NRC-ES artefact rule used in measure_affect: ES entry untranslated (es == every EN
    source) or the ES string is itself an NRC-EN word (cross-language homograph)."""
    rec = lex_es.get(es)
    if rec is None:
        return ""
    if rec["untranslated"]:
        return "untranslated"
    return "es_is_nrc_en_word" if es in lex_en else ""


def confound_tables(summary: dict, lex_en: dict, lex_es: dict) -> tuple[list, list]:
    """Flatten summary['if_confound'] / ['top50'] into a per-dim table and a top-50 list.
    Native names: rho_shift_vs_<freq_key>; abs_rho_max; freq_triggered (|rho| > CONF_RHO on
    any key); top50_frac_nrc_es_artefact; artefact_triggered (> 0.5, 'dominate'). The top-50
    list carries words, shift and the artefact flag only (no NRC lexicon scores; licence)."""
    usable = set(summary.get("usable_dims", DIMS))
    any_hit = bool(summary.get("if_confound_triggered"))
    rows, top_rows = [], []
    for d in DIMS:
        c = summary["if_confound"][d]
        rho = c["spearman_shift_vs_logfreq"]
        vals = [abs(rho[k]) for k in FREQ_KEYS if rho.get(k) is not None and not math.isnan(rho[k])]
        hit = bool(c["freq_triggered"] or c["artefact_triggered"])
        rows.append(dict(space=summary.get("tag"), dim=d, usable=d in usable,
                         **{f"rho_shift_vs_{k}": rho.get(k) for k in FREQ_KEYS},
                         abs_rho_max=max(vals) if vals else math.nan, conf_rho_bar=CONF_RHO,
                         freq_triggered=bool(c["freq_triggered"]),
                         top_n=TOP_N, top50_frac_nrc_es_artefact=c["top50_frac_nrc_es_artefact"],
                         artefact_bar=0.5, artefact_triggered=bool(c["artefact_triggered"]),
                         top50_unique_pairs=c["top50_unique_pairs"],
                         dim_branch=BRANCH_HIT if hit else BRANCH_MISS,
                         run_branch=BRANCH_HIT if any_hit else BRANCH_MISS, label=LABEL))
        for k, x in enumerate(summary["top50"][d], 1):
            top_rows.append(dict(space=summary.get("tag"), dim=d, rank=k, chapter=x["chapter"],
                                 row=x["row"], es=x["es"], en=x["en"], shift=x["shift"],
                                 nrc_es_artefact=bool(x["nrc_es_artefact"]),
                                 artefact_reason=artefact_reason(x["es"], lex_en, lex_es)))
    return rows, top_rows


def log_confound(rows: list, log=print) -> None:
    for r in rows:
        log(f"[affect] confound {r['dim']}: |rho(shift, logfreq)| es_linkset "
            f"{abs(r['rho_shift_vs_es_linkset_logfreq']):.3f} es_corpus "
            f"{abs(r['rho_shift_vs_es_corpus_logfreq']):.3f} en_corpus "
            f"{abs(r['rho_shift_vs_en_corpus_logfreq']):.3f} (bar {CONF_RHO}); top{TOP_N} "
            f"NRC-ES artefact frac {r['top50_frac_nrc_es_artefact']:.2f} (bar 0.5) -> {r['dim_branch']}")
    if rows:
        log(f"[affect] confound run branch: {rows[0]['run_branch']}")


def write_confound(out: Path, summary: dict, lex_en: dict, lex_es: dict, prov: dict, log=print) -> list:
    """<out stem>_confound.csv + _confound_top50.csv with rule-5 sidecars."""
    rows, top_rows = confound_tables(summary, lex_en, lex_es)
    log_confound(rows, log)
    c_out = out.with_name(out.stem + "_confound.csv")
    t_out = out.with_name(out.stem + "_confound_top50.csv")
    M.write_csv(c_out, rows)
    M.write_csv(t_out, top_rows)
    M.write_sidecar(c_out, rows, dict(prov, table="if_confound", sibling=M._rel(t_out)))
    M.write_sidecar(t_out, top_rows, dict(prov, table="if_confound_top50", sibling=M._rel(c_out)))
    return [c_out, t_out]


def confound_from_sidecar(sidecar: Path, lex_en: dict, lex_es: dict, log=print) -> list:
    """Re-derive the If-confound tables from an existing full-run aggregate sidecar (no
    embeddings loaded, no projection re-run). Writes next to the aggregate CSV."""
    sidecar = Path(sidecar)
    side = json.loads(sidecar.read_text(encoding="utf-8"))
    summ = side["summary"]
    if "if_confound" not in summ:
        raise SystemExit(f"ABORT: {sidecar} has no summary.if_confound (axes-only run?)")
    out = sidecar.with_name(sidecar.name.replace(".provenance.json", ".csv"))
    prov = dict(directive="",
                derived_from=dict(sidecar=M._rel(sidecar), sha256=M.sha256_file(sidecar),
                                  csv=M._rel(out), csv_sha256=side.get("sha256_csv"),
                                  git_hash=side.get("git_hash")),
                lexicon=dict(side.get("lexicon", {}), artefact_reason_from=M._rel(NRC_ES)),
                summary_tag=summ.get("tag"), usable_dims=summ.get("usable_dims"),
                note="values copied from the source sidecar summary; no re-projection")
    return write_confound(out, summ, lex_en, lex_es, prov, log)


# ---------------------------------------------------------------- main


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", choices=("esmod_enmod", "variantC"), default="esmod_enmod")
    ap.add_argument("--aligner", choices=("eflomal", "simalign"), default="eflomal")
    ap.add_argument("--chapters", nargs="*")
    ap.add_argument("--axes-only", action="store_true", help="sanity probe: axis fit + validity only")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20261027)
    ap.add_argument("--max-replicates", type=int, default=None)
    ap.add_argument("--src-vec", default=str(M.VEC_DIR / "wiki.es.align.top200k.vec"))
    ap.add_argument("--tgt-vec", default=str(M.VEC_DIR / "wiki.en.align.top200k.vec"))
    ap.add_argument("--vec-limit", type=int, default=200_000)
    ap.add_argument("--center", action="store_true",
                    help="subtract each language's top-200k unit centroid, re-normalise, refit "
                         "axes; adds scope=offset rows; outputs get a _centered stem; no per-word "
                         "NRC scores in the sidecar")
    ap.add_argument("--pair-offset", action="store_true",
                    help="step 4: mean proj_d(EN)-proj_d(W.ES) over covered held-out MUSE "
                         "es-en.5000-6500 pairs, uncentered axes; writes only <stem>_pairs.csv")
    ap.add_argument("--pairs-file", default=str(PAIRS_FILE))
    ap.add_argument("--out", help="aggregate CSV (siblings get _chapters/_axes/_confound suffixes)")
    ap.add_argument("--confound-from", metavar="SIDECAR",
                    help="only write the If-confound tables from an existing full-run aggregate "
                         "sidecar (no embeddings, no re-projection)")
    args = ap.parse_args(argv)

    t0 = time.time()
    lex_en, lex_es = load_nrc_en(), load_nrc_es()
    if args.confound_from:
        sc = Path(args.confound_from)
        written = confound_from_sidecar(sc if sc.is_absolute() else REPO_ROOT / sc, lex_en, lex_es)
        print(f"[affect] wrote {', '.join(M._rel(p) for p in written)} (+ .provenance.json)")
        return 0
    if args.pair_offset and (args.center or args.axes_only or args.chapters):
        raise SystemExit("ABORT: --pair-offset is exclusive with --center/--axes-only/--chapters")
    muse = M.load_muse()
    if args.pair_offset:
        pf = Path(args.pairs_file)
        pairs = load_pairs(pf)
        primary, reps, _, prov = M.build_spaces(args, muse)
        res = pair_offset(primary, reps, pairs, lex_en, log=lambda s: print(s, flush=True))
        stem = "measure_affect_vad" + ("" if args.space == "esmod_enmod" else f"_{args.space}") + "_pairs"
        out = Path(args.out) if args.out else OUTPUTS_EVAL / f"{stem}.csv"
        out = out if out.is_absolute() else REPO_ROOT / out
        prov.update(directive="",
                    pair_dict=dict(path=M._rel(pf), sha256=M.sha256_file(pf), n_pairs=len(pairs),
                                   n_covered=res["summary"]["n_covered"]),
                    lexicon=dict(name="NRC VAD v1 (axis fit only)", en=M._rel(NRC_EN),
                                 en_sha256=M.sha256_file(NRC_EN),
                                 licence="non-commercial research/educational; no redistribution",
                                 note="no per-word NRC scores in outputs"),
                    seed_dictionary=dict(path=M._rel(M.MUSE_DICT), sha256=M.sha256_file(M.MUSE_DICT)),
                    seconds=round(time.time() - t0, 1), summary=res["summary"], table="pair_offset")
        M.write_csv(out, res["rows"])
        M.write_sidecar(out, res["rows"], prov)
        print(f"[affect] wrote {M._rel(out)} (+ .provenance.json) in {time.time() - t0:.0f}s")
        return 0
    links, info = M.load_links(args.aligner, args.chapters) if not args.axes_only else ([], {})
    if not args.axes_only and not links:
        raise SystemExit("ABORT: no content links")
    primary, reps, _, prov = M.build_spaces(args, muse)
    res = measure_affect(primary, reps, links, info, lex_en, lex_es, args.boot, args.seed,
                         args.axes_only, center=args.center)
    stem = "measure_affect_vad" + ("" if args.space == "esmod_enmod" else f"_{args.space}")
    stem += "" if args.aligner == "eflomal" else f"_{args.aligner}"
    if args.chapters:
        stem += "_probe_" + "_".join(args.chapters)
    stem += "_centered" if args.center else ""
    out = Path(args.out) if args.out else OUTPUTS_EVAL / f"{stem}.csv"
    out = out if out.is_absolute() else REPO_ROOT / out
    ax_out = out.with_name(out.stem + "_axes.csv")
    prov.update(directive="",
                lexicon=dict(name="NRC VAD v1 (2022 translations)", manifest=M._rel(NRC_MANIFEST),
                             en=M._rel(NRC_EN), en_sha256=M.sha256_file(NRC_EN),
                             es=M._rel(NRC_ES), es_sha256=M.sha256_file(NRC_ES),
                             licence="non-commercial research/educational; no redistribution",
                             n_en=len(lex_en), n_es=len(lex_es)),
                seed_dictionary=dict(path=M._rel(M.MUSE_DICT), sha256=M.sha256_file(M.MUSE_DICT)),
                seconds=round(time.time() - t0, 1))
    if not args.axes_only:
        prov["links"] = dict(tag=f"{args.aligner}", manifest=M._rel(M.WA_MANIFEST),
                             manifest_sha256=M.sha256_file(M.WA_MANIFEST),
                             excluded_chapters=sorted(M.EXCLUDE_CHAPTERS))
    prov = dict(prov, summary=res["summary"])
    M.write_csv(ax_out, res["axis_rows"])
    M.write_sidecar(ax_out, res["axis_rows"], dict(prov, table="axes"))
    written = [ax_out]
    if not args.axes_only:
        ch_out = out.with_name(out.stem + "_chapters.csv")
        M.write_csv(out, res["rows"])
        M.write_csv(ch_out, res["chapter_rows"])
        M.write_sidecar(out, res["rows"], dict(prov, table="aggregate", siblings=[M._rel(ch_out), M._rel(ax_out)]))
        M.write_sidecar(ch_out, res["chapter_rows"], dict(prov, table="per_chapter", sibling=M._rel(out)))
        written += [out, ch_out]
        written += write_confound(out, res["summary"], lex_en, lex_es,
                                  dict(prov, summary=None, table_source="summary.if_confound"),
                                  log=lambda s: print(s, flush=True))
    print(f"[affect] verdict {res['summary']['axis_verdict']}", flush=True)
    print(f"[affect] wrote {', '.join(M._rel(p) for p in written)} (+ .provenance.json) "
          f"in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
