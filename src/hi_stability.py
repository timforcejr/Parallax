"""G-H2 — bootstrap stability of the HImod cell (models/hi/himod/).

Probe set = the 200 most frequent *content* words of the cell (frequency order of
boot00's vocabulary, Hindi function words dropped), restricted to words present in
every bootstrap model. Per probe: top-10 NN in each replicate (candidates = the
100k most frequent shared words), Jaccard averaged over replicate pairs.
**G-H2 = median >= 0.40**, coarse.
Same NN/Jaccard code as src/era_stability.py (imported, unchanged).

Writes outputs/eval/hi_stability.csv + rule-5 .provenance.json sidecar.

    python -u src/hi_stability.py [--cell himod]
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
from era_stability import load_kv, topk_sets  # noqa: E402
from paths import MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

HI_DIR = MODELS / "hi"
OUT = OUTPUTS_EVAL / "hi_stability.csv"

# Hindi function words (postpositions, pronouns, auxiliaries, conjunctions,
# particles, light verbs' inflections, numerals). Probes are content words only.
STOP_HI = set("""
के का की को में से पर ने और है हैं था थे थी थीं हो होता होती होते होना होने हुआ हुई हुए
एक यह वह ये वे इस उस इन उन इसे उसे इसका उसका इसकी उसकी इसके उसके इनके उनके इनका उनका
इनकी उनकी जो जिस जिसे जिसका जिसकी जिसके जिन जिनके जिनका जिनकी कि भी तो ही तक लिए लिये
साथ बाद द्वारा किया किए किये की गया गई गए गयी जाता जाती जाते जाना जाने जा कर करने करता
करती करते करना करें करे कहा कहते कहीं कुछ कई सभी सब अपने अपना अपनी या अब तब जब यदि
लेकिन परंतु परन्तु किन्तु किंतु क्योंकि इसलिए तथा एवं व अथवा नहीं न मैं हम तुम आप उन्होंने
इन्होंने उन्हें इन्हें हमें मुझे मेरा मेरी मेरे हमारा हमारी हमारे तुम्हारा आपका आपकी आपके
रहा रही रहे रहता रहती रहते दिया दी दिए दिये लिया ली लिए वाले वाला वाली बहुत अधिक कम
सकता सकती सकते सके चाहिए था जैसे जैसा जैसी वहाँ वहां यहाँ यहां कैसे क्या क्यों कौन
दो तीन चार पांच पाँच प्रति अन्य किसी कोई होकर करके ओर बीच पहले फिर वर्ष रूप
""".split())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cell", default="himod")
    ap.add_argument("--probes", type=int, default=200)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--max-candidates", type=int, default=100_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--root", default=None, help="models root (default models/hi)")
    args = ap.parse_args()

    d = (Path(args.root) if args.root else HI_DIR) / args.cell
    boots = sorted(d.glob("boot*.kv"))
    if len(boots) < 2:
        raise SystemExit(f"ABORT: {len(boots)} bootstrap models under {d} (<2)")
    kvs = [load_kv(p) for p in boots]
    shared = set(kvs[0].key_to_index)
    for kv in kvs[1:]:
        shared &= set(kv.key_to_index)
    ranked = [w for w in kvs[0].index_to_key if w in shared]
    probes = [w for w in ranked if w not in STOP_HI and len(w) >= 2][:args.probes]
    if len(probes) < 20:
        raise SystemExit(f"ABORT: only {len(probes)} probes — probe set broken")
    cand = list(dict.fromkeys(ranked[:args.max_candidates] + probes))

    per_model = [topk_sets(kv, probes, cand, args.topk) for kv in kvs]
    jac = {w: [] for w in probes}
    for a, b in combinations(range(len(per_model)), 2):
        for w in probes:
            A, B = per_model[a][w], per_model[b][w]
            jac[w].append(len(A & B) / len(A | B))
    means = np.asarray([np.mean(jac[w]) for w in probes])
    if not np.isfinite(means).all():
        raise SystemExit("ABORT: non-finite Jaccard")

    meta0 = json.loads((d / f"{boots[0].stem}.meta.json").read_text())
    row = {
        "cell": args.cell, "lang": "hi", "n_boot_models": len(boots),
        "boot_tokens": meta0.get("bootstrap_tokens"), "corpus": meta0.get("corpus"),
        "n_probes": len(probes), "topk": args.topk, "n_candidates": len(cand),
        "shared_vocab": len(shared),
        "median_jaccard": round(float(np.median(means)), 4),
        "mean_jaccard": round(float(means.mean()), 4),
        "p25_jaccard": round(float(np.percentile(means, 25)), 4),
        "p75_jaccard": round(float(np.percentile(means, 75)), 4),
        "G_H2_met": bool(np.median(means) >= 0.40),
        "label": f"coarse (n={len(boots)} bootstraps)",
        "full_vs_boot_median_jaccard": None, "full_vocab": None,
    }
    full = d / "full.kv"
    if full.exists():
        fkv = load_kv(full)
        fv = set(fkv.key_to_index)
        pf = [w for w in probes if w in fv]
        cf = [w for w in cand if w in fv]
        fs = topk_sets(fkv, pf, cf, args.topk)
        fj = {w: [] for w in pf}
        for kv in kvs:
            bs = topk_sets(kv, pf, cf, args.topk)
            for w in pf:
                fj[w].append(len(fs[w] & bs[w]) / len(fs[w] | bs[w]))
        row["full_vs_boot_median_jaccard"] = round(float(np.median([np.mean(fj[w]) for w in pf])), 4)
        row["full_vocab"] = len(fv)
    print(f"[{args.cell}] median Jaccard={row['median_jaccard']} over {len(probes)} probes, "
          f"{len(boots)} models; G-H2 {'MET' if row['G_H2_met'] else 'MISSED'} (coarse)", flush=True)

    out = Path(args.out) if args.out else OUT
    if not out.is_absolute():
        out = REPO_ROOT / out
    ensure_dir(out.parent)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        w.writeheader()
        w.writerow(row)

    import gensim
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip()
    side = dict(
        embeddings=[str(d.relative_to(REPO_ROOT)) if d.is_relative_to(REPO_ROOT) else str(d)], corpus_roots=[row["corpus"]],
        seed_dictionary=None, git_hash=git("rev-parse", "HEAD"),
        git_dirty=bool(git("status", "--porcelain")),
        eval_script=str(Path(__file__).relative_to(REPO_ROOT)), argv=sys.argv,
        interpreter=sys.executable, gensim_version=gensim.__version__, faiss_version=None,
        timestamp=datetime.now(timezone.utc).isoformat(),
        extra=dict(variant_tag="HImod (fastText sg, dim300, min_count5, max_final_vocab300k)",
                   gate="G-H2 median top-10 NN Jaccard >= 0.40 (coarse, n=3)",
                   G_H2_met=row["G_H2_met"], median_jaccard=row["median_jaccard"],
                   probe_source=f"{len(probes)} most frequent non-stopword types of boot00 "
                                "vocab shared by all replicates",
                   probes_head=probes[:30],
                   sha256_csv=hashlib.sha256(out.read_bytes()).hexdigest()))
    out.with_suffix(".provenance.json").write_text(json.dumps(side, indent=2, ensure_ascii=False))
    print(out.read_text())


if __name__ == "__main__":
    main()
