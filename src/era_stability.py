"""G-E3 — bootstrap stability + Quixote OOV per era cell.

For each cell in `models/era/<cell>/`:
  * probe set = the 200 most frequent *content* words of the Quixote text in that
    cell's language (EN: Ormsby PG996, ES: PG2000), restricted to words present in
    every model of the cell;
  * top-10 nearest neighbours of each probe in every bootstrap model, candidates
    restricted to the vocabulary shared by all models of the cell;
  * per-word Jaccard averaged over all model pairs; **G-E3 = median ≥ 0.40**;
  * Quixote OOV (type and token) against the cell's full-size vocabulary.

Writes `outputs/eval/era_stability.csv` + a rule-5 `.provenance.json` sidecar.
Read-only w.r.t. models; safe to re-run as more bootstraps land.

    python -u src/era_stability.py [--cells en1600 esmod] [--probes 200] [--topk 10]
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_RAW, MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

ERA_DIR = MODELS / "era"
OUT = OUTPUTS_EVAL / "era_stability.csv"
WORD_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

CELL_LANG = {"en1600": "en", "en1885": "en", "enmod": "en", "esmod": "es", "es1600": "es"}
QUIXOTE = {"en": "pg996.txt", "es": "pg2000.txt"}

STOP = {
    "en": set("""the of and to a in that is was it for he she i you we they with as his her
    their my your our not but be been being have has had do does did so no nor if then than
    or an at by on from this these those there here who whom which what when where how all
    any some such other more most much many one two said says will would shall should can
    could may might must am are were also very own too now just only same own into out up
    down over under again further once about against between through during before after
    above below off while both each few own s t don now""".split()),
    "es": set("""el la los las un una unos unas de del a al en y o pero que se lo le les su sus
    con por para como mas más no ni si sí ya es era son fue ser sido estar está estaba han
    ha había he hemos hay me te nos os yo tú él ella ellos ellas usted vos mi tu sus este
    esta estos estas ese esa esos esas aquel aquella aquello donde cuando quien quienes cual
    cuales porque aunque sin sobre entre hasta desde también muy todo toda todos todas otro
    otra otros otras dijo dice había ha así cosa cuanto tan bien aquí allí ahora después""".split()),
}


# Quixote gets the same normaliser the cell's training corpus got:
# only EN1600 (normalize:normalize_en). ENmod/EN1885/ESmod were trained un-normalised.
CELL_NORM = {"en1600": "en"}


def quixote_words(lang: str, cell: str | None = None) -> list[str]:
    txt = (DATA_RAW / "poc" / QUIXOTE[lang]).read_text(encoding="utf-8", errors="replace")
    a, b = txt.find("*** START"), txt.find("*** END")
    txt = txt[(txt.find("\n", a) if a >= 0 else 0):(b if b > 0 else len(txt))]
    if cell in CELL_NORM:
        from normalize import normalize_text
        txt = normalize_text(txt, CELL_NORM[cell])
    return [m.lower() for m in WORD_RE.findall(txt)]


def load_kv(path: Path):
    from gensim.models import KeyedVectors
    return KeyedVectors.load(str(path), mmap="r")


def topk_sets(kv, probes: list[str], cand: list[str], topk: int) -> dict[str, set]:
    idx = {w: i for i, w in enumerate(kv.index_to_key)}
    cidx = np.asarray([idx[w] for w in cand], dtype=np.int64)
    M = np.asarray(kv.vectors[cidx], dtype=np.float32)
    M /= np.linalg.norm(M, axis=1, keepdims=True) + 1e-9
    P = np.asarray([kv.vectors[idx[w]] for w in probes], dtype=np.float32)
    P /= np.linalg.norm(P, axis=1, keepdims=True) + 1e-9
    sims = P @ M.T
    cpos = {w: i for i, w in enumerate(cand)}
    for i, w in enumerate(probes):  # exclude self
        sims[i, cpos[w]] = -2.0
    out = {}
    order = np.argpartition(-sims, topk, axis=1)[:, :topk]
    for i, w in enumerate(probes):
        out[w] = {cand[j] for j in order[i]}
    return out


def eval_cell(cell: str, n_probes: int, topk: int, max_cand: int) -> dict | None:
    d = ERA_DIR / cell
    boots = sorted(d.glob("boot*.kv"))
    full = d / "full.kv"
    if len(boots) < 2:
        print(f"[{cell}] SKIP — {len(boots)} bootstrap models (<2)", flush=True)
        return None
    lang = CELL_LANG.get(cell) or ("es" if cell.startswith("es") else "en")
    kvs = [load_kv(p) for p in boots]
    shared = set(kvs[0].key_to_index)
    for kv in kvs[1:]:
        shared &= set(kv.key_to_index)

    qw = quixote_words(lang, cell)
    freq = Counter(qw)
    probes = [w for w, _ in freq.most_common()
              if w in shared and w not in STOP[lang] and len(w) > 2][:n_probes]
    if len(probes) < 20:
        raise SystemExit(f"ABORT: only {len(probes)} probe words for {cell} — probe set is broken")

    # candidate pool: the most frequent shared words (keeps the NN problem comparable
    # across cells of very different vocabulary size)
    ranked = [w for w in kvs[0].index_to_key if w in shared][:max_cand]
    cand = list(dict.fromkeys(ranked + probes))

    per_model = [topk_sets(kv, probes, cand, topk) for kv in kvs]
    jac = {w: [] for w in probes}
    for a, b in combinations(range(len(per_model)), 2):
        for w in probes:
            A, B = per_model[a][w], per_model[b][w]
            jac[w].append(len(A & B) / len(A | B))
    means = np.asarray([np.mean(jac[w]) for w in probes])
    if not np.isfinite(means).all():
        raise SystemExit(f"ABORT: non-finite Jaccard for {cell}")

    row = {
        "cell": cell, "lang": lang, "n_boot_models": len(boots),
        "boot_tokens": json.loads((d / f"{boots[0].stem}.meta.json").read_text()).get("bootstrap_tokens"),
        "n_probes": len(probes), "topk": topk, "n_candidates": len(cand),
        "shared_vocab": len(shared),
        "median_jaccard": round(float(np.median(means)), 4),
        "mean_jaccard": round(float(means.mean()), 4),
        "p25_jaccard": round(float(np.percentile(means, 25)), 4),
        "p75_jaccard": round(float(np.percentile(means, 75)), 4),
        "G_E3_met": bool(np.median(means) >= 0.40),
    }

    # secondary: full-size model vs each replicate (full = whole corpus, boots = 300M-token draws)
    row["full_vs_boot_median_jaccard"] = None
    if full.exists():
        fkv0 = load_kv(full)
        fv = set(fkv0.key_to_index)
        pf = [w for w in probes if w in fv]
        cf = [w for w in cand if w in fv]
        fs = topk_sets(fkv0, pf, cf, topk)
        fj = {w: [] for w in pf}
        for kv in kvs:
            bs = topk_sets(kv, pf, cf, topk)
            for w in pf:
                fj[w].append(len(fs[w] & bs[w]) / len(fs[w] | bs[w]))
        row["full_vs_boot_median_jaccard"] = round(float(np.median([np.mean(fj[w]) for w in pf])), 4)
        row["full_vs_boot_n_probes"] = len(pf)

    # Quixote OOV against the full-size cell vocabulary (that is ES1600's job too)
    if full.exists():
        fkv = load_kv(full)
        v = set(fkv.key_to_index)
        types = set(qw)
        row["full_vocab"] = len(v)
        row["quixote_oov_type"] = round(sum(1 for w in types if w not in v) / len(types), 4)
        row["quixote_oov_token"] = round(sum(1 for w in qw if w not in v) / len(qw), 4)
    else:
        row["full_vocab"] = row["quixote_oov_type"] = row["quixote_oov_token"] = None
    print(f"[{cell}] median Jaccard={row['median_jaccard']} over {len(probes)} probes, "
          f"{len(boots)} models; G-E3 {'MET' if row['G_E3_met'] else 'MISSED'}; "
          f"quixote OOV token={row['quixote_oov_token']}", flush=True)
    return row


def main() -> None:
    global OUT, ERA_DIR
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", nargs="*", default=None)
    ap.add_argument("--probes", type=int, default=200)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--out", default=None, help="output CSV (default outputs/eval/era_stability.csv); "
                    "use an interim-tagged name while replicates are still landing")
    ap.add_argument("--max-candidates", type=int, default=100_000)
    ap.add_argument("--model-dir", default=None,
                    help="cell-model root (default models/era), e.g. models/gpu_arm")
    args = ap.parse_args()
    if args.model_dir:
        ERA_DIR = Path(args.model_dir) if Path(args.model_dir).is_absolute() \
            else REPO_ROOT / args.model_dir
        if not ERA_DIR.is_dir():
            raise SystemExit(f"ABORT: --model-dir {ERA_DIR} is not a directory")

    cells = args.cells or [p.name for p in sorted(ERA_DIR.iterdir())
                           if p.is_dir() and p.name in CELL_LANG]
    rows = [r for r in (eval_cell(c, args.probes, args.topk, args.max_candidates)
                        for c in cells) if r]
    if not rows:
        raise SystemExit("ABORT: no cell had >=2 bootstrap models — nothing to score")

    if args.out:
        OUT = Path(args.out)
    if args.out and not OUT.is_absolute():
        OUT = REPO_ROOT / OUT
    ensure_dir(OUT.parent)
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, restval='')
        w.writeheader()
        w.writerows(rows)

    import gensim
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip()
    side = dict(
        embeddings=[str((ERA_DIR / r["cell"]).relative_to(REPO_ROOT)) for r in rows],
        corpus_roots=["data/clean/en1600.txt", "data/clean/en1885.txt",
                      "data/clean/enwiki.txt", "data/clean/eswiki.txt"],
        seed_dictionary=None, git_hash=git("rev-parse", "HEAD"),
        git_dirty=bool(git("status", "--porcelain")),
        eval_script=str(Path(__file__).relative_to(REPO_ROOT)), argv=sys.argv,
        interpreter=sys.executable, gensim_version=gensim.__version__, faiss_version=None,
        timestamp=datetime.now(timezone.utc).isoformat(),
        extra=dict(variant_tag="era cells (fastText sg, dim300, min_count5, max_final_vocab300k)"
                   + ("" if ERA_DIR == MODELS / "era" else f" — model root {ERA_DIR.name}"),
                   gate="G-E3 median top-10 NN Jaccard >= 0.40",
                   G_E3_met={r["cell"]: r["G_E3_met"] for r in rows},
                   median_jaccard={r["cell"]: r["median_jaccard"] for r in rows},
                   n_boot_models={r["cell"]: r["n_boot_models"] for r in rows},
                   full_vs_boot_median_jaccard={r["cell"]: r.get("full_vs_boot_median_jaccard") for r in rows},
                   quixote_oov_token={r["cell"]: r["quixote_oov_token"] for r in rows},
                   probe_source="200 most frequent non-stopword Quixote types (PG996 EN / PG2000 ES)",
                   sha256_csv=hashlib.sha256(OUT.read_bytes()).hexdigest()))
    OUT.with_suffix(".provenance.json").write_text(json.dumps(side, indent=2, default=float))
    print(OUT.read_text())


if __name__ == "__main__":
    main()
