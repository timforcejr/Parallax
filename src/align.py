"""— Procrustes alignment: within-language cross-era (EN) + cross-lingual (ES->EN).

Two subcommands, one shared orthogonal-Procrustes core (Hamilton 2016 / MUSE):

  era           EN1600->ENmod and EN1885->ENmod on a stable-anchor vocabulary
                (top-frequency in all three EN cells, bootstrap-stable, disjoint
                from the reported words). Per-word drift = 1 - cos(x_src W, x_tgt),
                95% CI from the 5 bootstrap models per cell (**coarse**, n=5).
                If a temporal-referencing table (src/temporal_ref.py) is present,
                the G-E5 Spearman rho between the two rankings is computed here.
                -> outputs/eval/era_drift.csv + .provenance.json

  crosslingual  ESmod->{ENmod, EN1885, EN1600} fitted on the MUSE ES-EN seed
                dictionary, scored with BLI P@1 (NN and CSLS) on a held-out slice.
                -> outputs/eval/align_crosslingual.csv + .provenance.json
                --src/--src-kv/--seed-dict/--std-train/--std-test/--script
                generalise it to any source cell (e.g. HImod, devanagari keys) plus an
                optional Variant C (--variant-c-src/--variant-c-tgt); with none of those
                flags the ES path above runs byte-identically.

Rotation matrices (300x300 float32, ~350 KB each) are written to models/align/.
Read-only w.r.t. the era cell models; never trains on Quixote.

    python -u src/align.py era [--rank-max 10000] [--anchor-rank 5000]
    python -u src/align.py crosslingual [--train 5000] [--test 1500]

Both accept --model-dir (default models/era), --align-dir (default models/align) and
--out (default the CSV named above), so a second model arm (e.g. models/gpu_arm) can be
scored without touching the defaults or overwriting the primary arm's rotations.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_RAW, MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402
import provstamp  # noqa: E402 

provstamp.register(__file__)

ERA_DIR = MODELS / "era"
ALIGN_DIR = MODELS / "align"
MUSE_DICT = DATA_RAW / "poc" / "muse_en-es.txt"  # "<en> <es>" per line
EN_CELLS = ("en1600", "en1885", "enmod")
TARGET_CELL = "enmod"
# -fix (2026-09-25): csls_scores was corrected to standard CSLS (Conneau et al.
# 2018 / MUSE); every BLI CSV row is tagged so downstream consumers can tell which
# formula produced p1_csls. See superseded_nonstandard_csls in the .provenance.json
# sidecars for the pre-fix numbers.
CSLS_VERSION = "standard-conneau2018"

# Function words / stopwords, used only to build the *content-only* anchor
# variant that 's If-confound branch asks for (headline anchors are not
# filtered this way).
EN_FUNCTION = set("""a an the of and to in that is was it for he she i you we they with as his
her their my your our not but be been being am are were have has had do does did so no nor if
then than or at by on from this these those there here who whom which what when where how all
any some such other more most much many one two will would shall should can could may might
must also very own too now just only same into out up down over under again further once about
against between through during before after above below off while both each few upon thou thee
thy thine hath doth shall unto yet nor per said says s t d ll re ve""".split())


# ---------------------------------------------------------------- core


def procrustes(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Orthogonal W (d x d) minimising ||X W - Y||_F, X/Y row-aligned pairs."""
    if X.shape != Y.shape or X.ndim != 2:
        raise ValueError(f"shape mismatch: {X.shape} vs {Y.shape}")
    U, _, Vt = np.linalg.svd(X.T.astype(np.float64) @ Y.astype(np.float64))
    return (U @ Vt).astype(np.float32)


def unit(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float32)
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-9)


def load_kv(path: Path):
    from gensim.models import KeyedVectors
    return KeyedVectors.load(str(path), mmap="r")


def vecs(kv, words: list[str]) -> np.ndarray:
    idx = np.asarray([kv.key_to_index[w] for w in words], dtype=np.int64)
    return np.asarray(kv.vectors[idx], dtype=np.float32)


def fit_pair(kv_src, kv_tgt, pairs: list[tuple[str, str]], normalize: bool = True):
    """Fit W on (src_word, tgt_word) pairs present in both vocabularies."""
    use = [(a, b) for a, b in pairs if a in kv_src.key_to_index and b in kv_tgt.key_to_index]
    if len(use) < 50:
        raise SystemExit(f"ABORT: only {len(use)} usable anchor pairs (<50)")
    X = vecs(kv_src, [a for a, _ in use])
    Y = vecs(kv_tgt, [b for _, b in use])
    if normalize:
        X, Y = unit(X), unit(Y)
    return procrustes(X, Y), len(use)


def _knn_mean_sim(A: np.ndarray, B: np.ndarray, k: int, chunk: int) -> np.ndarray:
    """For each row of A, the mean cosine to its k nearest neighbours in B (A, B
    L2-normalised, no self-exclusion — A and B are different point sets here)."""
    out = np.empty(A.shape[0], dtype=np.float32)
    for i in range(0, A.shape[0], chunk):
        s = A[i:i + chunk] @ B.T
        kk = min(k, s.shape[1])
        part = np.partition(-s, kk - 1, axis=1)[:, :kk]
        out[i:i + chunk] = (-part).mean(axis=1)
    return out


def csls_scores(Q: np.ndarray, M: np.ndarray, k: int = 10, chunk: int = 2048) -> np.ndarray:
    """Standard CSLS (Conneau et al. 2018, MUSE): CSLS(q, m) = 2 cos(q, m) - r_T(q) - r_S(m).

    Q, M assumed L2-normalised. r_T(q) = mean cosine of query q (a mapped source
    vector) to its k nearest neighbours in M, the target retrieval pool. r_S(m) =
    mean cosine of target word m to its k nearest neighbours in Q — note the
    source-side hubness pool is exactly the Q passed in by the caller (the mapped
    query set actually used for this retrieval, e.g. bli_hits' test-word batch),
    not the full mapped source vocabulary (MUSE's reference implementation uses
    the latter; documented here since callers here pass test-word-sized Q)."""
    rt = _knn_mean_sim(Q, M, k, chunk)  # r_T(q), one per query
    rs = _knn_mean_sim(M, Q, k, chunk)  # r_S(m), one per target/pool item
    out = np.empty((Q.shape[0], M.shape[0]), dtype=np.float32)
    for i in range(0, Q.shape[0], chunk):
        s = Q[i:i + chunk] @ M.T
        out[i:i + chunk] = 2.0 * s - rt[i:i + chunk, None] - rs[None, :]
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def save_rotation(name: str, W: np.ndarray, meta: dict) -> Path:
    ensure_dir(ALIGN_DIR)
    p = ALIGN_DIR / f"{name}.npz"
    np.savez_compressed(p, W=W, meta=np.array(json.dumps(meta)))
    return p


# ---------------------------------------------------------------- anchors


def nn_jaccard_stability(cell: str, words: list[str], topk: int = 10,
                         root: Path | None = None) -> dict[str, float]:
    """Mean pairwise top-k NN Jaccard across a cell's bootstrap models (same
    candidate pool = `words`), i.e. how reproducible each word's neighbourhood is.
    `root` = where the bootstrap models live (default: the scored arm, ERA_DIR)."""
    boots = sorted(((root or ERA_DIR) / cell).glob("boot*.kv"))
    sets = []
    for p in boots:
        kv = load_kv(p)
        keep = [w for w in words if w in kv.key_to_index]
        if len(keep) != len(words):
            return {}
        M = unit(vecs(kv, words))
        sims = M @ M.T
        np.fill_diagonal(sims, -2.0)
        order = np.argpartition(-sims, topk, axis=1)[:, :topk]
        sets.append([{words[j] for j in order[i]} for i in range(len(words))])
        del sims, M
    out = {}
    for i, w in enumerate(words):
        js = [len(sets[a][i] & sets[b][i]) / len(sets[a][i] | sets[b][i])
              for a, b in combinations(range(len(sets)), 2)]
        out[w] = float(np.mean(js)) if js else 0.0
    return out


def shared_ranked(kvs: dict, rank_max: int) -> list[str]:
    """Words in every cell's full vocabulary whose worst frequency rank <= rank_max,
    ordered by that worst rank (frequency proxy = gensim index order)."""
    pools = [set(kv.index_to_key[:rank_max]) for kv in kvs.values()]
    shared = set.intersection(*pools)
    worst = {w: max(kv.key_to_index[w] for kv in kvs.values()) for w in shared}
    return sorted(shared, key=lambda w: worst[w])


# ---------------------------------------------------------------- era


def cmd_era(args) -> None:
    fulls = {c: load_kv(ERA_DIR / c / "full.kv") for c in EN_CELLS}
    cand = shared_ranked(fulls, args.rank_max)
    print(f"[era] shared vocab within top-{args.rank_max} of all 3 EN cells: {len(cand)}", flush=True)

    # stability per candidate, averaged over the three cells (bootstrap agreement)
    # --stability-dir: borrow ANOTHER arm's bootstraps for the anchor filter only (word
    # selection; every vector scored below still comes from --model-dir). Default = ERA_DIR.
    stab_root = _abs(args.stability_dir) if getattr(args, "stability_dir", None) else ERA_DIR
    stab_cells = {c: nn_jaccard_stability(c, cand, root=stab_root) for c in EN_CELLS}
    for c in EN_CELLS:
        if len(list((stab_root / c).glob("boot*.kv"))) < 2 or not stab_cells[c]:
            print(f"[era] WARNING: no usable bootstrap stability for {c} under {stab_root} "
                  "(<2 boots or vocab mismatch) -> treated as 0; anchor split degenerates",
                  flush=True)
    stab = {w: float(np.mean([stab_cells[c].get(w, 0.0) for c in EN_CELLS])) for w in cand}
    med = float(np.median(list(stab.values())))
    print(f"[era] median cross-bootstrap NN-Jaccard over candidates: {med:.3f}", flush=True)

    # anchors = high-frequency AND stable; reported words = the rest (disjoint)
    hi = [w for w in cand[:args.anchor_rank]]
    anchors = [w for w in hi if stab[w] >= med]
    anchors_content = [w for w in anchors if w not in EN_FUNCTION]
    report = [w for w in cand if w not in set(anchors)]
    print(f"[era] anchors={len(anchors)} (content-only variant={len(anchors_content)}), "
          f"reported words={len(report)}", flush=True)

    anchor_sets = {"freqstable": anchors, "content": anchors_content}
    rows: list[dict] = []
    diag: dict = {}
    for src in ("en1600", "en1885"):
        drift_variant = {}
        for tag, anc in anchor_sets.items():
            W, n = fit_pair(fulls[src], fulls[TARGET_CELL], [(w, w) for w in anc])
            Xs = unit(vecs(fulls[src], report)) @ W
            Yt = unit(vecs(fulls[TARGET_CELL], report))
            d = 1.0 - np.sum(unit(Xs) * Yt, axis=1)
            drift_variant[tag] = d
            if tag == "freqstable":
                headline, n_anchor = d, n
                save_rotation(f"W_{src}_to_{TARGET_CELL}", W,
                              dict(src=src, tgt=TARGET_CELL, anchors=len(anc), scope="full",
                                   anchor_set=tag, dim=int(W.shape[0])))
        rho_anchor = spearman(drift_variant["freqstable"], drift_variant["content"])

        # bootstrap replicates -> coarse CI (n=5)
        boot_d = []
        for b in range(args.boots):
            ps, pt = ERA_DIR / src / f"boot{b:02d}.kv", ERA_DIR / TARGET_CELL / f"boot{b:02d}.kv"
            if not (ps.exists() and pt.exists()):
                continue
            ks, kt = load_kv(ps), load_kv(pt)
            anc_b = [w for w in anchors if w in ks.key_to_index and w in kt.key_to_index]
            Wb, _ = fit_pair(ks, kt, [(w, w) for w in anc_b])
            ok = np.asarray([w in ks.key_to_index and w in kt.key_to_index for w in report])
            db = np.full(len(report), np.nan, dtype=np.float32)
            words_ok = [w for w, o in zip(report, ok) if o]
            Xb = unit(unit(vecs(ks, words_ok)) @ Wb)
            Yb = unit(vecs(kt, words_ok))
            db[ok] = 1.0 - np.sum(Xb * Yb, axis=1)
            boot_d.append(db)
            if args.save_boot_rotations:  # per-seed transients: off by default (data_artifacts.md)
                save_rotation(f"W_{src}_to_{TARGET_CELL}_boot{b:02d}", Wb,
                              dict(src=src, tgt=TARGET_CELL, anchors=len(anc_b),
                                   scope=f"boot{b:02d}", anchor_set="freqstable",
                                   dim=int(Wb.shape[0])))
        B = np.vstack(boot_d) if boot_d else np.full((1, len(report)), np.nan)
        lo = np.nanpercentile(B, 2.5, axis=0)
        hi_ci = np.nanpercentile(B, 97.5, axis=0)
        bmean = np.nanmean(B, axis=0)
        rank_src = np.asarray([fulls[src].key_to_index[w] for w in report])
        rank_tgt = np.asarray([fulls[TARGET_CELL].key_to_index[w] for w in report])
        diag[f"{src}->{TARGET_CELL}"] = dict(
            n_anchors=n_anchor, n_words=len(report),
            mean_drift=round(float(headline.mean()), 4),
            median_drift=round(float(np.median(headline)), 4),
            anchor_self_drift=round(float(np.mean(
                1.0 - np.sum(unit(unit(vecs(fulls[src], anchors)) @ procrustes(
                    unit(vecs(fulls[src], anchors)), unit(vecs(fulls[TARGET_CELL], anchors))))
                    * unit(vecs(fulls[TARGET_CELL], anchors)), axis=1))), 4),
            rho_anchor_variants=round(rho_anchor, 4),
            rho_drift_vs_srcfreq=round(spearman(headline, rank_src), 4),
            rho_drift_vs_tgtfreq=round(spearman(headline, rank_tgt), 4),
            n_boot=int(B.shape[0]))
        print(f"[era] {src}->{TARGET_CELL}: mean drift {headline.mean():.4f}, "
              f"anchors {n_anchor}, boot n={B.shape[0]}, rho(anchor variants)={rho_anchor:.3f}, "
              f"rho(drift, freq rank)={diag[f'{src}->{TARGET_CELL}']['rho_drift_vs_srcfreq']:.3f}",
              flush=True)
        for i, w in enumerate(report):
            rows.append(dict(
                word=w, src_cell=src, tgt_cell=TARGET_CELL, method="procrustes",
                drift_full=round(float(headline[i]), 5),
                drift_boot_mean=round(float(bmean[i]), 5) if np.isfinite(bmean[i]) else "",
                ci_lo=round(float(lo[i]), 5) if np.isfinite(lo[i]) else "",
                ci_hi=round(float(hi_ci[i]), 5) if np.isfinite(hi_ci[i]) else "",
                ci_coarse=True, n_boot=int(np.sum(np.isfinite(B[:, i]))),
                rank_src=int(rank_src[i]), rank_tgt=int(rank_tgt[i]),
                anchor_stability=round(stab[w], 4)))

    # ---- G-E5: Procrustes vs temporal referencing
    ge5 = {}
    tr_path = Path(args.tempref) if args.tempref else OUTPUTS_EVAL / "tempref_drift.csv"
    if args.no_tempref:
        tr_path = Path("/nonexistent/tempref_disabled.csv")
    if not tr_path.is_absolute():
        tr_path = REPO_ROOT / tr_path
    tr_by_word: dict[str, dict[str, float]] = {}
    if tr_path.exists():
        with tr_path.open() as f:
            for r in csv.DictReader(f):
                tr_by_word.setdefault(r["word"], {})[f"{r['src_cell']}->{r['tgt_cell']}"] = float(r["drift"])
    for src in ("en1600", "en1885"):
        key = f"{src}->{TARGET_CELL}"
        pr = {r["word"]: r["drift_full"] for r in rows if r["src_cell"] == src}
        shared = [w for w in pr if w in tr_by_word and key in tr_by_word[w]]
        if len(shared) >= 100:
            rho = spearman(np.asarray([pr[w] for w in shared]),
                           np.asarray([tr_by_word[w][key] for w in shared]))
            ge5[key] = dict(spearman_rho=round(rho, 4), n_shared=len(shared),
                            G_E5_met=bool(rho >= 0.50))
            print(f"[G-E5] {key}: rho={rho:.4f} on {len(shared)} words -> "
                  f"{'MET' if rho >= 0.50 else 'MISSED'} (gate 0.50)", flush=True)
        else:
            ge5[key] = dict(spearman_rho=None, n_shared=len(shared), G_E5_met=None)
            print(f"[G-E5] {key}: no temporal-referencing table ({tr_path}) — rho not computed",
                  flush=True)
    for r in rows:  # carry the TR value per word for downstream 
        r["drift_tempref"] = round(tr_by_word.get(r["word"], {}).get(
            f"{r['src_cell']}->{r['tgt_cell']}", float("nan")), 5) if r["word"] in tr_by_word else ""
        if r["drift_tempref"] != "" and not np.isfinite(r["drift_tempref"]):
            r["drift_tempref"] = ""

    out = _out(args, "era_drift.csv")
    write_csv(out, rows)
    write_sidecar(out, rows, extra=dict(
        variant_tag="cross-era Procrustes, EN only",
        anchor_rule=f"shared vocab in top-{args.anchor_rank} of all 3 EN cells with "
                    f"cross-bootstrap NN-Jaccard >= cohort median ({med:.3f}); "
                    "reported words are disjoint from the anchors",
        n_anchors=len(anchors), n_anchors_content=len(anchors_content),
        n_reported_words=len(report), ci_note=f"95% CI from {args.boots} bootstrap models — " + ("COARSE (n=5)" if args.boots <= 5 else f"less coarse (n={args.boots})"),
        gate="G-E5 Spearman rho >= 0.50 (Procrustes vs temporal referencing)",
        G_E5=ge5, per_pair=diag, tempref_table=str(tr_path.relative_to(REPO_ROOT))
        if tr_path.exists() else None,
        model_dir=_rel(ERA_DIR), align_dir=_rel(ALIGN_DIR), stability_dir=_rel(stab_root),
        rotations=[_rel(ALIGN_DIR / f'W_{s}_to_{TARGET_CELL}.npz')
                   for s in ('en1600', 'en1885')]),
        embeddings=[_rel(ERA_DIR / c) for c in EN_CELLS], seed_dictionary=None)
    print(f"[era] wrote {out} ({len(rows)} rows)", flush=True)


# ---------------------------------------------------------------- crosslingual


def load_muse() -> list[tuple[str, str]]:
    if not MUSE_DICT.exists():
        raise SystemExit(f"ABORT: MUSE seed dictionary not found at {MUSE_DICT}")
    pairs = []
    for line in MUSE_DICT.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) == 2:
            pairs.append((t[1].lower(), t[0].lower()))  # (es, en) — file is "<en> <es>"
    return pairs


# ---- generalised seed dictionaries (any source language -> EN)


def normalize_src_word(word: str, script: str = "latin") -> str | None:
    """Normalise a dictionary source-language key exactly like the training corpus.

    latin      -> lower().
    devanagari -> src/preprocess.py's tokenizer (NFC, ZWJ/ZWNJ stripped, nukta and
                  chandrabindu kept); the key must come out as ONE Devanagari token
                  identical to the whole normalised string, else None (e.g. Latin-script
                  or punctuation 'Hindi' entries, multi-token keys)."""
    if script == "latin":
        return word.lower()
    if script == "devanagari":
        import unicodedata
        from preprocess import _ZW_RE, tokenize
        full = unicodedata.normalize("NFC", _ZW_RE.sub("", word)).lower()
        toks = tokenize(word, script="devanagari")
        return toks[0] if len(toks) == 1 and toks[0] == full else None
    raise ValueError(f"unknown script {script!r}")


def load_seed_dict(path: Path, order: str = "en-src", script: str = "latin"):
    """Read a MUSE-style two-column dictionary (whitespace/tab separated).

    order='en-src' for files like en-es.txt / en-hi.txt, 'src-en' for hi-en.txt.
    Returns (pairs [(src, en)], stats) with the source side normalised per `script`."""
    path = Path(path)
    if not path.exists():
        raise SystemExit(f"ABORT: seed dictionary not found at {path}")
    if order not in ("en-src", "src-en"):
        raise ValueError(f"order must be en-src or src-en, got {order!r}")
    pairs, n_lines, n_bad_src = [], 0, 0
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) != 2:
            continue
        n_lines += 1
        en, src = (t[0], t[1]) if order == "en-src" else (t[1], t[0])
        s = normalize_src_word(src, script)
        if s is None:
            n_bad_src += 1
            continue
        pairs.append((s, en.lower()))
    pairs = list(dict.fromkeys(pairs))
    return pairs, dict(n_lines=n_lines, n_dropped_not_single_token=n_bad_src,
                       n_pairs=len(pairs), n_src_words=len({a for a, _ in pairs}))


# Devanagari consonant -> coarse Latin class; vowels/matras/virama drop out of the
# consonant skeleton. Used only to flag transliterated loanwords/names in the seed
# dictionary (Researcher memo: 'baseball -> बेसबॉल'), never to transform keys.
_DEVA_CONS = {chr(0x0915 + i): c for i, c in enumerate(
    # U+0915 क .. U+0939 ह (35 code points, incl. the rare ऩ U+0929, ऱ U+0931, ऴ U+0934)
    ["k", "k", "g", "g", "n",  "c", "c", "j", "j", "n",  "t", "t", "d", "d", "n",
     "t", "t", "d", "d", "n", "n",  "p", "f", "b", "b", "m",  "", "r", "r", "l", "l", "l",
     "v", "s", "s", "s", ""])}
_DEVA_CONS["\u0902"] = "n"  # anusvara
# base + nukta (U+093C); NFC leaves these decomposed (U+0958-095F are composition exclusions)
_DEVA_NUKTA = {"\u0915": "k", "\u0916": "k", "\u0917": "g", "\u091c": "z", "\u0921": "r",
               "\u0922": "r", "\u092b": "f", "\u092f": ""}


def deva_skeleton(word: str) -> str:
    import unicodedata
    w = unicodedata.normalize("NFD", word)
    out = []
    for i, ch in enumerate(w):
        if ch == "\u093c":
            continue
        if i + 1 < len(w) and w[i + 1] == "\u093c" and ch in _DEVA_NUKTA:
            out.append(_DEVA_NUKTA[ch])
        else:
            out.append(_DEVA_CONS.get(ch, ""))
    return _collapse("".join(out))


def en_skeleton(word: str) -> str:
    w = word.lower()
    for a, b in (("ph", "f"), ("ch", "C"), ("sh", "s"), ("th", "t"), ("ck", "k"),
                 ("x", "ks"), ("qu", "kv"), ("w", "v"), ("q", "k")):
        w = w.replace(a, b)
    # soft c -> s, hard c -> k; 'ch' (placeholder C) -> Devanagari च class 'c'
    w = "".join(("s" if nxt in "eiy" else "k") if ch == "c" else ch
                for ch, nxt in zip(w, w[1:] + " "))
    w = w.replace("C", "c")
    return _collapse("".join(ch for ch in w if ch in "bcdfgjklmnprstvz"))


def _collapse(s: str) -> str:
    return "".join(ch for i, ch in enumerate(s) if i == 0 or ch != s[i - 1])


def is_translit_pair(src_deva: str, en: str, thresh: float = 0.8) -> bool:
    """True when the Hindi word's consonant skeleton matches the English word's
    (a transliterated loanword or name, e.g. बेसबॉल/baseball -> 'bsbl'/'bsbl')."""
    from difflib import SequenceMatcher
    a, b = deva_skeleton(src_deva), en_skeleton(en)
    if min(len(a), len(b)) < 2 or a[0] != b[0]:
        return False
    return SequenceMatcher(None, a, b).ratio() >= thresh


def freq_split(src_kv, usable: list[tuple[str, str]], n_train: int, n_test: int):
    """protocol: unique source words of `usable`, ordered by source-model frequency
    rank; train = first n_train words, test = the next n_test (disjoint source words)."""
    seen, order = {}, []
    for a, b in usable:
        if a not in seen:
            seen[a] = len(order)
            order.append(a)
    rank = {w: src_kv.key_to_index[w] for w in order}
    order.sort(key=lambda w: rank[w])
    return set(order[:n_train]), [w for w in order[n_train:n_train + n_test]]


def gold_map(pairs) -> dict[str, set[str]]:
    gold: dict[str, set[str]] = {}
    for a, b in pairs:
        gold.setdefault(a, set()).add(b)
    return gold


def bli_hits(src_kv, tkv, W, test_w: list[str], gold: dict, pool_n: int):
    """Per-test-word P@1 hits (NN, CSLS) retrieving from the target's top-`pool_n`
    words plus every gold answer (so each test word is answerable)."""
    pool_n = min(pool_n, len(tkv.index_to_key))
    pool = list(tkv.index_to_key[:pool_n])
    # ensure every gold answer is retrievable
    pool += [b for w in test_w for b in gold[w] if b not in set(pool)]
    pool = list(dict.fromkeys(pool))
    M = unit(vecs(tkv, pool))
    Q = unit(vecs(src_kv, test_w))
    if W is not None:
        Q = unit(Q @ W)
    nn = (Q @ M.T).argmax(axis=1)
    cs = csls_scores(Q, M).argmax(axis=1)
    hit_nn = np.asarray([pool[nn[i]] in gold[w] for i, w in enumerate(test_w)], dtype=bool)
    hit_cs = np.asarray([pool[cs[i]] in gold[w] for i, w in enumerate(test_w)], dtype=bool)
    return hit_nn, hit_cs, len(pool)


def cmd_crosslingual(args) -> None:
    if args.src != "esmod" or args.seed_dict or args.std_train or args.variant_c_src:
        return cmd_crosslingual_generic(args)
    src_kv = load_kv(ERA_DIR / "esmod" / "full.kv")
    pairs = load_muse()
    rows, diag = [], {}
    for tgt in EN_CELLS:
        tkv = load_kv(ERA_DIR / tgt / "full.kv")
        usable = [(a, b) for a, b in pairs if a in src_kv.key_to_index and b in tkv.key_to_index]
        # split by source word so train/test share no ES word (MUSE protocol)
        train_w, test_w = freq_split(src_kv, usable, args.train, args.test)
        train_pairs = [(a, b) for a, b in usable if a in train_w]
        gold = gold_map(usable)

        W, n = fit_pair(src_kv, tkv, train_pairs)
        save_rotation(f"W_esmod_to_{tgt}", W, dict(src="esmod", tgt=tgt, anchors=n,
                                                   scope="full", anchor_set="muse", dim=300))
        hit_nn, hit_cs, pool_len = bli_hits(src_kv, tkv, W, test_w, gold, args.pool)
        p1_nn, p1_cs = float(hit_nn.mean()), float(hit_cs.mean())
        seed_cov = round(len(usable) / len(pairs), 4)
        diag[f"esmod->{tgt}"] = dict(p1_nn=round(p1_nn, 4), p1_csls=round(p1_cs, 4),
                                     n_train_pairs=n, n_test_words=len(test_w),
                                     retrieval_pool=pool_len, seed_pair_coverage=seed_cov)
        rows.append(dict(src_cell="esmod", tgt_cell=tgt, variant_tag=f"A-procrustes-esmod-{tgt}",
                         method="procrustes-muse", n_seed_pairs=len(pairs), n_usable_pairs=len(usable),
                         seed_pair_coverage=seed_cov, n_train_pairs=n, n_test_words=len(test_w),
                         retrieval_pool=pool_len, p1_nn=round(p1_nn, 4), p1_csls=round(p1_cs, 4),
                         csls_version=CSLS_VERSION, poc_baseline_p1=0.19))
        print(f"[bli] esmod->{tgt}: P@1 NN={p1_nn:.4f} CSLS={p1_cs:.4f} "
              f"(train {n} pairs, test {len(test_w)} words, pool {pool_len})", flush=True)

    out = _out(args, "align_crosslingual.csv")
    write_csv(out, rows)
    write_sidecar(out, rows, extra=dict(
        variant_tag="cross-lingual Procrustes sanity (ESmod -> EN cells); owns the headline",
        gate="G-E6: modern pair >= 0.75 P@1; historical pairs >= 70% of the measured modern P@1",
        per_pair=diag, poc_baseline="Quixote-only word2vec POC P@1 ~= 0.19",
        split="train = the args.train most frequent ES seed words, test = the next args.test "
              "(disjoint source words, MUSE protocol)",
        rotations=[_rel(ALIGN_DIR / f'W_esmod_to_{t}.npz') for t in EN_CELLS],
        model_dir=_rel(ERA_DIR), align_dir=_rel(ALIGN_DIR),
        csls_version=CSLS_VERSION,
        csls_fix_note="2026-09-25: csls_scores corrected to standard CSLS (Conneau et al. "
                      "2018 / MUSE) — the old code computed target-word hubness (r_S) against "
                      "other target words instead of against the mapped source/query pool. "
                      "NN P@1 unchanged; only p1_csls moved.",
        superseded_nonstandard_csls=dict(
            note="pre-fix p1_csls from the buggy formula, by src->tgt",
            **{f"esmod->{t}": v for t, v in
               zip(EN_CELLS, [0.182, 0.422, 0.7993])})
        if ERA_DIR.resolve() == (MODELS / "era").resolve() else None,  # gensim arm only
        ),
        embeddings=[_rel(ERA_DIR / "esmod")] + [_rel(ERA_DIR / c) for c in EN_CELLS],
        seed_dictionary=str(MUSE_DICT.relative_to(REPO_ROOT)))
    print(f"[bli] wrote {out}", flush=True)


def load_vec_normalised(path: Path, limit: int, script: str):
    """Stream the first `limit` rows of a .vec (e.g. Facebook's wiki.*.align.vec; a
    truncated top-N prefix is fine) and re-key it with the corpus normalisation
    (first = most frequent occurrence kept on collisions)."""
    from gensim.models import KeyedVectors
    raw = KeyedVectors.load_word2vec_format(str(path), binary=False, limit=limit)
    keys, idx = [], []
    seen = set()
    for i, k in enumerate(raw.index_to_key):
        nk = normalize_src_word(k, script)
        if nk is None or nk in seen:
            continue
        seen.add(nk)
        keys.append(nk)
        idx.append(i)
    kv = KeyedVectors(vector_size=raw.vector_size)
    kv.add_vectors(keys, np.asarray(raw.vectors[idx], dtype=np.float32))
    return kv


def cmd_crosslingual_generic(args) -> None:
    """any source cell -> EN target(s), on one or two held-out protocols.

    d13-freqslice : --seed-dict (full dictionary), 's split — unique source words
                    ranked by source-model frequency, train = top --train, test = next
                    --test; gold = every dictionary translation in the target vocab.
    muse-std      : --std-train / --std-test (MUSE's 0-5000 / 5000-6500 files); W fit on
                    the train file, gold = the test file's translations.
    Optional Variant C (--variant-c-src/--variant-c-tgt): pre-aligned vectors scored on
    the SAME test words (W = identity), plus A re-scored on the shared subset."""
    src = args.src
    src_kv_path = Path(args.src_kv) if args.src_kv else ERA_DIR / src / "full.kv"
    if not src_kv_path.is_absolute():
        src_kv_path = REPO_ROOT / src_kv_path
    src_kv = load_kv(src_kv_path)
    tgts = args.tgt or (list(EN_CELLS) if src == "esmod" else [TARGET_CELL])
    translit = args.script == "devanagari" and not args.no_translit_filter

    protocols = {}  # name -> (train_pairs_all, test_pairs_all, dict stats, dict path(s))
    if args.seed_dict:
        pairs, st = load_seed_dict(Path(args.seed_dict), args.dict_order, args.script)
        protocols["d13-freqslice"] = dict(pairs=pairs, stats=st, files=[args.seed_dict])
    if args.std_train:
        if not args.std_test:
            raise SystemExit("ABORT: --std-train needs --std-test")
        tr, st_tr = load_seed_dict(Path(args.std_train), args.std_order, args.script)
        te, st_te = load_seed_dict(Path(args.std_test), args.std_order, args.script)
        protocols["muse-std"] = dict(train=tr, test=te, stats=dict(train=st_tr, test=st_te),
                                     files=[args.std_train, args.std_test])
    if not protocols:
        raise SystemExit("ABORT: give --seed-dict and/or --std-train/--std-test")

    vc_src = vc_tgt = None
    if args.variant_c_src:
        print(f"[varC] loading {args.variant_c_src} / {args.variant_c_tgt} "
              f"(top {args.variant_c_limit})", flush=True)
        vc_src = load_vec_normalised(_abs(args.variant_c_src), args.variant_c_limit, args.script)
        vc_tgt = load_vec_normalised(_abs(args.variant_c_tgt), args.variant_c_limit, "latin")

    rows, diag = [], {}
    in_src = src_kv.key_to_index
    for tgt in tgts:
        tkv = load_kv(ERA_DIR / tgt / "full.kv")
        in_tgt = tkv.key_to_index
        for pname, P in protocols.items():
            if pname == "d13-freqslice":
                all_pairs = P["pairs"]
                usable = [(a, b) for a, b in all_pairs if a in in_src and b in in_tgt]
                train_w, test_w = freq_split(src_kv, usable, args.train, args.test)
                train_pairs = [(a, b) for a, b in usable if a in train_w]
                gold_all = gold_map(all_pairs)
                gold = gold_map(usable)
            else:
                all_pairs = P["train"] + P["test"]
                train_pairs = [(a, b) for a, b in P["train"] if a in in_src and b in in_tgt]
                test_usable = [(a, b) for a, b in P["test"] if a in in_src and b in in_tgt]
                usable = train_pairs + test_usable
                gold_all = gold_map(P["test"])
                gold = gold_map(test_usable)
                test_w = list(dict.fromkeys(a for a, _ in test_usable))
                overlap = set(test_w) & {a for a, _ in train_pairs}
                if overlap:
                    print(f"[warn] {len(overlap)} muse-std test words also in train", flush=True)
            src_words = {a for a, _ in all_pairs}
            src_cov = len({a for a in src_words if a in in_src}) / max(1, len(src_words))
            pair_cov = len(usable) / max(1, len(all_pairs))
            W, n = fit_pair(src_kv, tkv, train_pairs)
            if pname == args.save_protocol:
                save_rotation(f"W_{src}_to_{tgt}", W, dict(
                    src=src, tgt=tgt, anchors=n, scope="full", anchor_set=f"muse:{pname}",
                    dim=int(W.shape[0]), src_kv=_rel(src_kv_path)))
            hit_nn, hit_cs, pool_len = bli_hits(src_kv, tkv, W, test_w, gold, args.pool)
            tl = np.asarray([any(is_translit_pair(w, e) for e in gold_all.get(w, gold[w]))
                             for w in test_w], dtype=bool) if translit else np.zeros(len(test_w), bool)

            def row(variant, subset, mask, hn, hc, pool_n, n_train, method, tgt_name, tlv):
                r = dict(src_cell=src if variant.startswith("A") else "wiki.align",
                         tgt_cell=tgt_name, variant_tag=variant, method=method,
                         protocol=pname, subset=subset,
                         n_seed_pairs=len(all_pairs), n_usable_pairs=len(usable),
                         seed_pair_coverage=round(pair_cov, 4),
                         src_word_coverage=round(src_cov, 4), n_train_pairs=n_train,
                         n_test_words=int(mask.sum()), retrieval_pool=pool_n,
                         p1_nn=round(float(hn[mask].mean()), 4) if mask.any() else "",
                         p1_csls=round(float(hc[mask].mean()), 4) if mask.any() else "",
                         translit_share=round(float(tlv[mask].mean()), 4) if mask.any() else "",
                         csls_version=CSLS_VERSION,
                         gate_G_H3_csls_ge_0_30=(bool(hc[mask].mean() >= 0.30)
                                                 if variant.startswith("A") and mask.any() else ""))
                rows.append(r)
                print(f"[bli] {variant} {pname}/{subset} {r['src_cell']}->{tgt_name}: "
                      f"P@1 NN={r['p1_nn']} CSLS={r['p1_csls']} (n={r['n_test_words']}, "
                      f"train {n_train}, pool {pool_n})", flush=True)

            vA = f"A-{args.variant_tag or src}"
            everything = np.ones(len(test_w), bool)
            row(vA, "all", everything, hit_nn, hit_cs, pool_len, n, "procrustes-muse", tgt, tl)
            if translit:
                row(vA, "no-translit", ~tl, hit_nn, hit_cs, pool_len, n, "procrustes-muse", tgt, tl)
            key = f"{src}->{tgt}/{pname}"
            diag[key] = dict(p1_nn=round(float(hit_nn.mean()), 4),
                             p1_csls=round(float(hit_cs.mean()), 4), n_train_pairs=n,
                             n_test_words=len(test_w), retrieval_pool=pool_len,
                             seed_pair_coverage=round(pair_cov, 4),
                             src_word_coverage=round(src_cov, 4),
                             translit_test_share=round(float(tl.mean()), 4),
                             translit_examples=[(w, sorted(gold[w])[0]) for w, f
                                                in zip(test_w, tl) if f][:15])

            if vc_src is not None and tgt == TARGET_CELL:
                cov = [w for w in test_w if w in vc_src.key_to_index
                       and any(e in vc_tgt.key_to_index for e in gold[w])]
                gold_c = {w: {e for e in gold[w] if e in vc_tgt.key_to_index} for w in cov}
                cn, cc, cpool = bli_hits(vc_src, vc_tgt, None, cov, gold_c, args.pool)
                idx = {w: i for i, w in enumerate(test_w)}
                shared = np.zeros(len(test_w), bool)
                shared[[idx[w] for w in cov]] = True
                tl_c = tl[[idx[w] for w in cov]]
                vC = f"C-{args.variant_tag or src}"
                allc = np.ones(len(cov), bool)
                row(vC, "shared-with-A", allc, cn, cc, cpool, 0, "pretrained-aligned",
                    "wiki.en.align", tl_c)
                if translit:
                    row(vC, "shared-with-A/no-translit", ~tl_c, cn, cc, cpool, 0,
                        "pretrained-aligned", "wiki.en.align", tl_c)
                row(vA, "shared-with-C", shared, hit_nn, hit_cs, pool_len, n,
                    "procrustes-muse", tgt, tl)
                if translit:
                    row(vA, "shared-with-C/no-translit", shared & ~tl, hit_nn, hit_cs, pool_len,
                        n, "procrustes-muse", tgt, tl)
                diag[key]["variant_c"] = dict(n_shared=len(cov), p1_nn=round(float(cn.mean()), 4),
                                              p1_csls=round(float(cc.mean()), 4),
                                              retrieval_pool=cpool,
                                              src_vocab=len(vc_src.index_to_key),
                                              tgt_vocab=len(vc_tgt.index_to_key))

    out = _out(args, f"align_crosslingual_{src}.csv")
    write_csv(out, rows)
    dicts = sorted({f for P in protocols.values() for f in P["files"]})
    write_sidecar(out, rows, extra=dict(
        variant_tag=f"cross-lingual Procrustes {src} -> {','.join(tgts)} "
                    f"(A-{args.variant_tag or src}); Variant C = Facebook wiki.*.align.vec",
        gate="G-H3: A CSLS P@1 >= 0.30 on held-out dictionary pairs",
        per_pair=diag, dict_stats={k: P["stats"] for k, P in protocols.items()},
        src_script=args.script,
        normalisation="source keys via src/preprocess.py tokenize(script=...) (NFC, "
                      "ZWJ/ZWNJ stripped, nukta/chandrabindu kept); keys that are not one "
                      "Devanagari token dropped; EN side lower()",
        translit_filter=("test word flagged if any gold pair's consonant skeletons match "
                         "(difflib ratio >= 0.8, len >= 2, same first consonant), see align.is_translit_pair"
                         if translit else None),
        split=dict(**({"d13-freqslice": f"unique source words of the full dictionary in both "
                       f"vocabularies, ranked by source-model frequency; train = top "
                       f"{args.train}, test = next {args.test}"} if "d13-freqslice" in protocols
                      else {}),
                   **({"muse-std": "train = MUSE 0-5000 file, test = MUSE 5000-6500 file, "
                       "in-vocabulary pairs only"} if "muse-std" in protocols else {})),
        retrieval="top --pool target words + all gold answers; CSLS k=10",
        variant_c=dict(src=args.variant_c_src, tgt=args.variant_c_tgt,
                       limit=args.variant_c_limit) if vc_src is not None else None,
        rotation_protocol=args.save_protocol,
        rotations=[_rel(ALIGN_DIR / f"W_{src}_to_{t}.npz") for t in tgts],
        model_dir=_rel(ERA_DIR), align_dir=_rel(ALIGN_DIR),
        csls_version=CSLS_VERSION,
        csls_fix_note="2026-09-25: csls_scores corrected to standard CSLS (Conneau et al. "
                      "2018 / MUSE) — the old code computed target-word hubness (r_S) against "
                      "other target words instead of against the mapped source/query pool. "
                      "NN P@1 unchanged; only p1_csls (A and C) moved.",
        superseded_nonstandard_csls=(dict(
            note="pre-fix p1_csls from the buggy formula",
            **{f"{k}/A_all": v["p1_csls"] for k, v in
               {"d13-freqslice": dict(p1_csls=0.386), "muse-std": dict(p1_csls=0.438)}.items()},
            **{f"{k}/C_shared-with-A": v["p1_csls"] for k, v in
               {"d13-freqslice": dict(p1_csls=0.368), "muse-std": dict(p1_csls=0.3275)}.items()})
            if src == "himod" and tgts == ["enmod"] else None),
        ),
        embeddings=[_rel(src_kv_path.parent)] + [_rel(ERA_DIR / t) for t in tgts]
        + ([args.variant_c_src, args.variant_c_tgt] if vc_src is not None else []),
        seed_dictionary=dicts)
    print(f"[bli] wrote {out} ({len(rows)} rows)", flush=True)


def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


# ---------------------------------------------------------------- io


def _rel(p: Path) -> str:
    p = Path(p)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _out(args, default_name: str) -> Path:
    if not getattr(args, "out", None):
        return OUTPUTS_EVAL / default_name
    p = Path(args.out)
    return p if p.is_absolute() else REPO_ROOT / p


def write_csv(path: Path, rows: list[dict]) -> None:
    ensure_dir(path.parent)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)


def embedding_records(paths) -> list[dict]:
    """Rule-5 `embeddings[{path,mtime,sha256}]`. A directory (model cell) is hashed via its
    full.kv (`sha256_of` names the file); a missing path records nulls (never raises)."""
    out = []
    for p in dict.fromkeys(str(x) for x in paths):
        ap = _abs(p)
        f = ap / "full.kv" if ap.is_dir() else ap
        rec = dict(path=_rel(ap), mtime=None, sha256=None)
        if f.is_file():
            h = hashlib.sha256()
            with f.open("rb") as fh:
                for blk in iter(lambda: fh.read(1 << 22), b""):
                    h.update(blk)
            rec.update(mtime=f.stat().st_mtime, sha256=h.hexdigest())
            if f != ap:
                rec["sha256_of"] = _rel(f)
        out.append(rec)
    return out


def write_sidecar(path: Path, rows: list[dict], extra: dict, embeddings, seed_dictionary) -> None:
    import gensim
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip()
    extra = dict(extra, n_rows=len(rows), sha256_csv=hashlib.sha256(path.read_bytes()).hexdigest())
    side = dict(embeddings=embedding_records(embeddings),
                corpus_roots=["data/clean/en1600.txt", "data/clean/en1885.txt",
                              "data/clean/enwiki.txt", "data/clean/eswiki.txt"],
                seed_dictionary=seed_dictionary, git_hash=git("rev-parse", "HEAD"),
                git_dirty=bool(git("status", "--porcelain")),
                eval_script=str(Path(__file__).relative_to(REPO_ROOT)), argv=sys.argv,
                interpreter=sys.executable, gensim_version=gensim.__version__, faiss_version=None,
                timestamp=datetime.now(timezone.utc).isoformat(), extra=extra,
                **provstamp.start_stamp())  # additive start-time fields; git_hash stays write-time
    path.with_suffix(".provenance.json").write_text(json.dumps(side, indent=2, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("era")
    e.add_argument("--rank-max", type=int, default=10_000)
    e.add_argument("--anchor-rank", type=int, default=5_000)
    e.add_argument("--boots", type=int, default=5)
    e.add_argument("--save-boot-rotations", action="store_true",
                   help="also persist the per-bootstrap W (regenerable in seconds; off by default)")
    e.add_argument("--tempref", default=None, help="temporal-referencing CSV (default "
                                                   "outputs/eval/tempref_drift.csv)")
    e.add_argument("--no-tempref", action="store_true",
                   help="skip the G-E5 temporal-referencing comparison (e.g. a second model "
                        "arm whose trainer differs from the tempref table's)")
    e.add_argument("--stability-dir", default=None,
                   help="bootstrap-model root used ONLY for the anchor stability filter "
                        "(default: --model-dir). For an arm without bootstraps yet.")
    e.set_defaults(func=cmd_era)
    c = sub.add_parser("crosslingual")
    c.add_argument("--train", type=int, default=5_000)
    c.add_argument("--test", type=int, default=1_500)
    c.add_argument("--pool", type=int, default=200_000)
    # generalisation; with none of these set the ES->EN path runs unchanged
    c.add_argument("--src", default="esmod", help="source cell name (default esmod)")
    c.add_argument("--src-kv", default=None,
                   help="source KeyedVectors (default <model-dir>/<src>/full.kv)")
    c.add_argument("--tgt", nargs="+", default=None,
                   help="target EN cell(s) (default: all 3 for esmod, else enmod)")
    c.add_argument("--seed-dict", default=None,
                   help="full MUSE-style dictionary for the frequency-slice protocol")
    c.add_argument("--dict-order", choices=("en-src", "src-en"), default="en-src",
                   help="column order of --seed-dict (en-hi.txt = en-src)")
    c.add_argument("--std-train", default=None, help="MUSE standard train file (0-5000)")
    c.add_argument("--std-test", default=None, help="MUSE standard test file (5000-6500)")
    c.add_argument("--std-order", choices=("en-src", "src-en"), default="src-en",
                   help="column order of --std-train/--std-test (hi-en.*.txt = src-en)")
    c.add_argument("--script", choices=("latin", "devanagari"), default="latin",
                   help="source-side key normalisation (match src/preprocess.py --script)")
    c.add_argument("--no-translit-filter", action="store_true",
                   help="skip the transliterated-loanword subset rows (devanagari only)")
    c.add_argument("--save-protocol", default="muse-std",
                   help="whose W is saved to <align-dir>/W_<src>_to_<tgt>.npz")
    c.add_argument("--variant-tag", default=None, help="tag suffix, e.g. hi -> A-hi / C-hi")
    c.add_argument("--variant-c-src", default=None, help="pre-aligned source .vec (Variant C)")
    c.add_argument("--variant-c-tgt", default=None, help="pre-aligned EN .vec (Variant C)")
    c.add_argument("--variant-c-limit", type=int, default=200_000)
    c.set_defaults(func=cmd_crosslingual)
    for sp in (e, c):
        sp.add_argument("--model-dir", default=None,
                        help="cell-model root (default models/era)")
        sp.add_argument("--align-dir", default=None,
                        help="where rotations W_*.npz go (default models/align)")
        sp.add_argument("--out", default=None, help="output CSV (default per subcommand)")
    args = ap.parse_args()
    global ERA_DIR, ALIGN_DIR
    if args.model_dir:
        ERA_DIR = Path(args.model_dir) if Path(args.model_dir).is_absolute() \
            else REPO_ROOT / args.model_dir
        if not ERA_DIR.is_dir():
            raise SystemExit(f"ABORT: --model-dir {ERA_DIR} is not a directory")
    if args.align_dir:
        ALIGN_DIR = Path(args.align_dir) if Path(args.align_dir).is_absolute() \
            else REPO_ROOT / args.align_dir
    args.func(args)


if __name__ == "__main__":
    main()
