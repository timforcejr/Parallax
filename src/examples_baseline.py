"""random-pair BASELINE for the Examples view (LaBSE cosine, original space, same definition as examples_view).

PRE-REGISTERED RULE (fixed before computing): for each pair type (zh, hi), take the 10 intended-good rows. The
baseline is the cosine of every English source (row i) against every NON-matching translation (row j != i) among
those 10 good rows = 10 x 9 = 90 mismatched pairs. No sampling, no seed. Stats: mean, median, min, max, 5th and
95th percentile (numpy linear). Also report the fraction of the 10 good and 10 bad real pairs strictly above the
baseline 95th percentile. Cosines are of unit LaBSE sentence vectors; reuses examples_view.read_rows / quixote_align.get_model.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402
import examples_view as ev  # noqa: E402

RULE = ("mismatched pairs: each English source of the 10 intended-good rows vs every non-matching translation "
        "among those 10 rows (10x9=90); no sampling")


def baseline_stats(E, T):
    """E, T: unit-normalised (n,d) arrays of the good rows (row i matches row i). Returns (stats, cosines)."""
    S = np.asarray(E, dtype=np.float64) @ np.asarray(T, dtype=np.float64).T
    mask = ~np.eye(S.shape[0], dtype=bool)
    v = S[mask]
    st = dict(n=int(v.size), mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()),
              max=float(v.max()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))
    return st, v


def frac_above(cosines, thr):
    c = list(cosines)
    return float(sum(1 for x in c if x > thr) / len(c)) if c else float("nan")


def run_pair(pair, out_dir, root=REPO_ROOT, threads=8):
    import quixote_align
    rows = ev.read_rows(pair, root)
    m = quixote_align.get_model(threads)
    enc = lambda xs: m.encode(xs, normalize_embeddings=True, batch_size=16, convert_to_numpy=True)
    E = enc([r["english"] for r in rows]).astype(np.float64)
    T = enc([r["translation"] for r in rows]).astype(np.float64)
    real = {r["id"]: float(E[i] @ T[i]) for i, r in enumerate(rows)}
    gi = [i for i, r in enumerate(rows) if r["label_intended"] == "good"]
    st, v = baseline_stats(E[gi], T[gi])
    good = [real[rows[i]["id"]] for i in gi]
    bad = [real[r["id"]] for r in rows if r["label_intended"] == "bad"]
    doc = dict(pair=pair, rule=RULE, label=ev.BASELINE_LABEL, baseline=st,
               real=dict(good_mean=float(np.mean(good)), bad_mean=float(np.mean(bad)),
                         n_good=len(good), n_bad=len(bad),
                         frac_good_above_p95=frac_above(good, st["p95"]),
                         frac_bad_above_p95=frac_above(bad, st["p95"])),
               baseline_cosines=[round(float(x), 6) for x in sorted(v)])
    out = Path(out_dir) / f"examples_baseline_{pair}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, sort_keys=True, indent=1), encoding="utf-8")
    csv_path = Path(root) / ev.SRC_DIR / ev.CSV_NAME[pair]
    inputs = {ev.SRC_DIR + "/" + ev.CSV_NAME[pair]: ev.sha256_file(csv_path)}
    sc = ev.build_sidecar(out.name, inputs, dict(script="src/examples_baseline.py", rule=RULE))
    sc["script"] = "src/examples_baseline.py"
    Path(str(out) + ".provenance.json").write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
    return out, doc


def main(argv=None):
    import shutil
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/eval"))
    ap.add_argument("--site", default=str(REPO_ROOT / "demo/site/examples_view"))
    a = ap.parse_args(argv)
    for p in ("zh", "hi"):
        out, doc = run_pair(p, a.out)
        shutil.copyfile(out, Path(a.site) / f"baseline_{p}.json")
        print(p, doc["baseline"], doc["real"])


if __name__ == "__main__":
    main()
