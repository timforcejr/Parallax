"""GPU robustness arm — the ONE cross-arm read (results-level only).

The GPU trainer (`src/train_embed_gpu.py`) failed parity with gensim
, so no model from one arm is ever compared with a
model from the other. Each arm is scored on its own by `src/align.py`:

    gensim arm: outputs/eval/era_drift.csv, align_crosslingual.csv
    GPU arm   : outputs/eval/gpu_arm_era_drift.csv, gpu_arm_align_crosslingual.csv
                (align.py era/crosslingual --model-dir models/gpu_arm ...)

This script only lines up those already-computed per-word / per-pair results:

  * Spearman rho between the two arms' per-word drift (EN1600->ENmod, EN1885->ENmod;
    words reported by both arms) + a percentile bootstrap CI over words;
  * each arm's rho vs the temporal-referencing ranking (tempref_drift.csv, same words);
  * top-k / bottom-k drifter overlap between arms (chance = k / n_shared);
  * mean / median drift and anchor self-drift side by side, and the era ordering
    (EN1600 drift > EN1885 drift) per arm, raw and anchor-self-corrected;
  * BLI P@1 (NN, CSLS) per ESmod->EN pair, side by side;
  * stability side by side if a GPU-arm stability CSV exists (bootstraps pending).

    python -u src/gpu_arm_robustness.py   # -> outputs/eval/gpu_arm_robustness.csv + sidecar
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

ARMS = {
    "gensim": dict(drift="era_drift.csv", bli="align_crosslingual.csv", stab="era_stability.csv"),
    "gpu": dict(drift="gpu_arm_era_drift.csv", bli="gpu_arm_align_crosslingual.csv",
                stab="gpu_arm_stability.csv"),
}
TEMPREF = "tempref_drift.csv"
PAIRS = ("en1600->enmod", "en1885->enmod")


# ---------------------------------------------------------------- pure core (tested)


def spearman(a, b) -> float:
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def rho_boot_ci(a: np.ndarray, b: np.ndarray, n_boot: int = 2000, seed: int = 0,
                alpha: float = 0.05) -> tuple[float, float, float]:
    """Spearman rho of (a, b) and a percentile bootstrap CI resampling items (words)."""
    from scipy.stats import rankdata
    a, b = np.asarray(a, float), np.asarray(b, float)
    rho = spearman(a, b)
    rng = np.random.default_rng(seed)
    n = len(a)
    reps = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        ra, rb = rankdata(a[idx]), rankdata(b[idx])
        reps[i] = np.corrcoef(ra, rb)[0, 1]
    lo, hi = np.nanpercentile(reps, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return rho, float(lo), float(hi)


def extreme_overlap(words: list[str], a: np.ndarray, b: np.ndarray, k: int) -> dict:
    """Fraction of the top-k (most drifted) and bottom-k (least drifted) words shared
    between two scorings of the same word list; chance level = k / n."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    oa, ob = np.argsort(-a, kind="stable"), np.argsort(-b, kind="stable")
    top = len({words[i] for i in oa[:k]} & {words[i] for i in ob[:k]}) / k
    bot = len({words[i] for i in oa[-k:]} & {words[i] for i in ob[-k:]}) / k
    return dict(top=top, bottom=bot, chance=k / len(words))


def paired_diff_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 2000, seed: int = 0):
    """Mean of x - y over paired items, percentile bootstrap CI, share of x > y."""
    d = np.asarray(x, float) - np.asarray(y, float)
    rng = np.random.default_rng(seed)
    reps = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)])
    lo, hi = np.percentile(reps, [2.5, 97.5])
    return float(d.mean()), float(lo), float(hi), float((d > 0).mean())


# ---------------------------------------------------------------- io


def read(name: str, required: bool = True) -> list[dict] | None:
    p = OUTPUTS_EVAL / name
    if not p.exists():
        if required:
            raise SystemExit(f"ABORT: missing {p}")
        return None
    with p.open() as f:
        return list(csv.DictReader(f))


def side(name: str) -> dict:
    return json.loads((OUTPUTS_EVAL / name).with_suffix(".provenance.json").read_text())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(OUTPUTS_EVAL / "gpu_arm_robustness.csv"))
    ap.add_argument("--topk", type=int, default=50)
    ap.add_argument("--n-boot", type=int, default=2000)
    args = ap.parse_args()
    out = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    rows: list[dict] = []

    def add(section, key, metric, g=None, p=None, value=None, lo=None, hi=None, n=None, note=""):
        r4 = lambda x: None if x is None else round(float(x), 4)
        rows.append(dict(section=section, key=key, metric=metric, gensim=r4(g), gpu=r4(p),
                         value=r4(value), ci_lo=r4(lo), ci_hi=r4(hi), n=n, note=note))

    drift = {a: read(ARMS[a]["drift"]) for a in ARMS}
    pp = {a: side(ARMS[a]["drift"])["extra"]["per_pair"] for a in ARMS}
    tr: dict[str, dict[str, float]] = {}
    for r in read(TEMPREF):
        tr.setdefault(f"{r['src_cell']}->{r['tgt_cell']}", {})[r["word"]] = float(r["drift"])

    full = {a: {} for a in ARMS}  # arm -> pair -> word -> drift_full
    for a in ARMS:
        for r in drift[a]:
            full[a].setdefault(f"{r['src_cell']}->{r['tgt_cell']}", {})[r["word"]] = \
                float(r["drift_full"])

    for key in PAIRS:
        g, p = full["gensim"][key], full["gpu"][key]
        shared = sorted(set(g) & set(p))
        if len(shared) < 100:
            raise SystemExit(f"ABORT: only {len(shared)} shared reported words for {key}")
        ga, pa = np.asarray([g[w] for w in shared]), np.asarray([p[w] for w in shared])
        rho, lo, hi = rho_boot_ci(ga, pa, args.n_boot, seed=1)
        add("cross_arm", key, "spearman_rho_drift_full", value=rho, lo=lo, hi=hi, n=len(shared),
            note=f"per-word drift rank agreement, words reported by both arms "
                 f"(gensim {len(g)}, gpu {len(p)}); 95% bootstrap CI over words")
        ov = extreme_overlap(shared, ga, pa, args.topk)
        add("cross_arm", key, f"top{args.topk}_most_drifted_overlap", value=ov["top"],
            n=args.topk, note=f"chance {ov['chance']:.3f}")
        add("cross_arm", key, f"bottom{args.topk}_least_drifted_overlap", value=ov["bottom"],
            n=args.topk, note=f"chance {ov['chance']:.3f}")

        # each arm vs temporal referencing (the TR table is a gensim-trained joint model:
        # for the GPU arm this is a cross-trainer, results-level agreement)
        tw = [w for w in shared if w in tr.get(key, {})]
        t = np.asarray([tr[key][w] for w in tw])
        rg = rho_boot_ci(np.asarray([g[w] for w in tw]), t, args.n_boot, seed=2)
        rp = rho_boot_ci(np.asarray([p[w] for w in tw]), t, args.n_boot, seed=2)
        add("vs_tempref", key, "spearman_rho_vs_tempref", g=rg[0], p=rp[0], n=len(tw),
            note=f"same {len(tw)} words; CI gensim [{rg[1]:.3f},{rg[2]:.3f}] "
                 f"gpu [{rp[1]:.3f},{rp[2]:.3f}]; G-E5 gate 0.50")

        for m in ("mean_drift", "median_drift", "anchor_self_drift", "n_anchors", "n_words"):
            add("drift_summary", key, m, g=pp["gensim"][key][m], p=pp["gpu"][key][m])
        add("drift_summary", key, "mean_drift_minus_anchor_self",
            g=pp["gensim"][key]["mean_drift"] - pp["gensim"][key]["anchor_self_drift"],
            p=pp["gpu"][key]["mean_drift"] - pp["gpu"][key]["anchor_self_drift"],
            note="drift above the anchor noise floor")
        add("drift_summary", key, "mean_drift_on_shared_words", g=ga.mean(), p=pa.mean(),
            n=len(shared))

    # ---- era ordering: EN1600 drift > EN1885 drift, within each arm (paired over words)
    for a in ARMS:
        a16, a85 = full[a]["en1600->enmod"], full[a]["en1885->enmod"]
        ws = sorted(set(a16) & set(a85))
        m, lo, hi, share = paired_diff_ci(np.asarray([a16[w] for w in ws]),
                                          np.asarray([a85[w] for w in ws]), args.n_boot, seed=3)
        add("era_ordering", a, "mean_drift_en1600_minus_en1885", value=m, lo=lo, hi=hi,
            n=len(ws), note=f"paired over words; share of words with en1600>en1885 = {share:.3f}")
        d = pp[a]
        corr = ((d["en1600->enmod"]["mean_drift"] - d["en1600->enmod"]["anchor_self_drift"])
                - (d["en1885->enmod"]["mean_drift"] - d["en1885->enmod"]["anchor_self_drift"]))
        add("era_ordering", a, "anchor_corrected_gap_en1600_minus_en1885", value=corr,
            note="(mean - anchor self) en1600 minus same for en1885; >0 = ordering holds")
        add("era_ordering", a, "ordering_holds", value=float(lo > 0 and corr > 0),
            note="1 = paired CI excludes 0 AND anchor-corrected gap > 0")
    g16 = full["gensim"]["en1600->enmod"]
    p16 = full["gpu"]["en1600->enmod"]
    g85, p85 = full["gensim"]["en1885->enmod"], full["gpu"]["en1885->enmod"]
    ws = sorted(set(g16) & set(p16) & set(g85) & set(p85))
    rho, lo, hi = rho_boot_ci(np.asarray([g16[w] - g85[w] for w in ws]),
                              np.asarray([p16[w] - p85[w] for w in ws]), args.n_boot, seed=4)
    add("cross_arm", "en1600-en1885", "spearman_rho_per_word_era_gap", value=rho, lo=lo, hi=hi,
        n=len(ws), note="rank agreement of each word's (en1600 - en1885) drift gap")

    # ---- BLI side by side
    bli = {a: {r["tgt_cell"]: r for r in read(ARMS[a]["bli"])} for a in ARMS}
    for tgt in ("enmod", "en1885", "en1600"):
        for m in ("p1_nn", "p1_csls"):
            add("bli", f"esmod->{tgt}", m, g=bli["gensim"][tgt][m], p=bli["gpu"][tgt][m],
                n=int(bli["gpu"][tgt]["n_test_words"]),
                note=f"csls {bli['gensim'][tgt].get('csls_version')}/"
                     f"{bli['gpu'][tgt].get('csls_version')}" if m == "p1_csls" else "")
        add("bli", f"esmod->{tgt}", "p1_csls_ratio_to_modern",
            g=float(bli["gensim"][tgt]["p1_csls"]) / float(bli["gensim"]["enmod"]["p1_csls"]),
            p=float(bli["gpu"][tgt]["p1_csls"]) / float(bli["gpu"]["enmod"]["p1_csls"]),
            note="G-E6 bar 0.70")

    # ---- stability side by side (only once the GPU bootstraps exist)
    st_g, st_p = read(ARMS["gensim"]["stab"]), read(ARMS["gpu"]["stab"], required=False)
    used = [ARMS["gensim"]["drift"], ARMS["gpu"]["drift"], ARMS["gensim"]["bli"],
            ARMS["gpu"]["bli"], TEMPREF]
    if st_p:
        sg, sp = {r["cell"]: r for r in st_g}, {r["cell"]: r for r in st_p}
        for cell in sorted(set(sg) & set(sp)):
            for m in ("median_jaccard", "full_vs_boot_median_jaccard"):
                if m in sg[cell] and m in sp[cell]:
                    add("stability", cell, m, g=sg[cell][m], p=sp[cell][m],
                        note="G-E3 gate 0.40" if m == "median_jaccard" else "")
        used += [ARMS["gensim"]["stab"], ARMS["gpu"]["stab"]]
    else:
        add("stability", "all", "pending", note="GPU bootstraps not finished; no gpu_arm_stability.csv")

    ensure_dir(out.parent)
    cols = ["section", "key", "metric", "gensim", "gpu", "value", "ci_lo", "ci_hi", "n", "note"]
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)

    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip()
    sc = dict(embeddings=["models/era", "models/gpu_arm"],
              corpus_roots=["data/clean/en1600.txt", "data/clean/en1885.txt",
                            "data/clean/enwiki.txt", "data/clean/eswiki.txt"],
              seed_dictionary="data/raw/poc/muse_en-es.txt", git_hash=git("rev-parse", "HEAD"),
              git_dirty=bool(git("status", "--porcelain")),
              eval_script=str(Path(__file__).relative_to(REPO_ROOT)), argv=sys.argv,
              interpreter=sys.executable, gensim_version=None, faiss_version=None,
              timestamp=datetime.now(timezone.utc).isoformat(),
              extra=dict(variant_tag="GPU robustness arm vs gensim arm (results-level only)",
                         inputs=[f"outputs/eval/{u}" for u in used],
                         input_sha256={u: hashlib.sha256((OUTPUTS_EVAL / u).read_bytes()).hexdigest()
                                       for u in used},
                         n_boot=args.n_boot, topk=args.topk,
                         note="no model from one arm is compared with a model from the other "
                              "(GPU trainer parity FAIL, gpu_pilot.md); only per-word/per-pair "
                              "results are lined up. GPU-arm anchors were selected with the "
                              "gensim arm's bootstrap stability (GPU boots pending) — see "
                              "gpu_arm_era_drift.provenance.json stability_dir.",
                         n_rows=len(rows),
                         sha256_csv=hashlib.sha256(out.read_bytes()).hexdigest()))
    out.with_suffix(".provenance.json").write_text(json.dumps(sc, indent=2, default=float))
    print(out.read_text())


if __name__ == "__main__":
    main()
