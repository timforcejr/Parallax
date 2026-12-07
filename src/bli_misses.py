"""S-5: top-N Variant C CSLS misses on the MUSE 1.5k test set (reproduction, not re-score).

Replays the logged `align.py crosslingual` run (argv + inputs read from its provenance
sidecar), asserts the Variant C `p1_csls` / `n_shared` it recomputes equal the logged values
exactly (else exit 2, nothing written), then lists the most frequent misses (source-vocab rank
order) with C's top-1 CSLS answer and the gold set, for the Reviewer's inflection-mismatch
label. Variant C uses no W (pre-aligned); the committed A-refit W sha is recorded only.
Run:  "$NLP_PYTHON" -u src/bli_misses.py        (CPU; ~1 min, <3 GB)
Writes outputs/eval/variantC_muse1k5_top50_misses.csv + .provenance.json."""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align as A  # noqa: E402
from paths import OUTPUTS_EVAL, REPO_ROOT  # noqa: E402

LOGGED = "outputs/eval/align_crosslingual_variantC_es_muse1k5.provenance.json"
OUT = OUTPUTS_EVAL / "variantC_muse1k5_top50_misses.csv"
W_SHA_PREFIX = "bac76ac6"
COLS = ["miss_rank", "src_word", "src_vocab_rank", "csls_top1", "nn_top1", "gold"]


def variant_c_detail(vc_src, vc_tgt, test_w, gold, pool_n):
    """bli_hits-equivalent for W=None that also returns the retrieved words."""
    pool_n = min(pool_n, len(vc_tgt.index_to_key))
    pool = list(vc_tgt.index_to_key[:pool_n])
    seen = set(pool)
    for w in test_w:
        for b in gold[w]:
            if b not in seen:
                seen.add(b)
                pool.append(b)
    M = A.unit(A.vecs(vc_tgt, pool))
    Q = A.unit(A.vecs(vc_src, test_w))
    nn = (Q @ M.T).argmax(axis=1)
    cs = A.csls_scores(Q, M).argmax(axis=1)
    cs_w = [pool[i] for i in cs]
    nn_w = [pool[i] for i in nn]
    hit_cs = np.asarray([c in gold[w] for w, c in zip(test_w, cs_w)], dtype=bool)
    hit_nn = np.asarray([c in gold[w] for w, c in zip(test_w, nn_w)], dtype=bool)
    return hit_nn, hit_cs, cs_w, nn_w, len(pool)


def top_misses(vc_src, test_w, gold, hit_cs, cs_w, nn_w, topn):
    """Misses ordered by Variant C source-vocab rank (most frequent first)."""
    miss = [i for i in range(len(test_w)) if not hit_cs[i]]
    miss.sort(key=lambda i: vc_src.key_to_index[test_w[i]])
    return [dict(miss_rank=r + 1, src_word=test_w[i], src_vocab_rank=vc_src.key_to_index[test_w[i]],
                 csls_top1=cs_w[i], nn_top1=nn_w[i], gold="|".join(sorted(gold[test_w[i]])))
            for r, i in enumerate(miss[:topn])]


def _parse_logged_argv(argv):
    c = argparse.ArgumentParser()
    for f, t, d in [("--pool", int, 200_000), ("--src", str, "esmod"), ("--variant-tag", str, None),
                    ("--std-train", str, None), ("--std-test", str, None), ("--std-order", str, "src-en"),
                    ("--script", str, "latin"), ("--variant-c-src", str, None),
                    ("--variant-c-tgt", str, None), ("--variant-c-limit", int, 200_000),
                    ("--align-dir", str, None), ("--out", str, None)]:
        c.add_argument(f, type=t, default=d)
    c.add_argument("--tgt", nargs="+", default=None)
    return c.parse_args(argv[2:])  # drop "src/align.py crosslingual"


def reproduce(logged_path: Path):
    side = json.loads(logged_path.read_text())
    a = _parse_logged_argv(side["argv"])
    pair = side["extra"]["per_pair"]["esmod->enmod/muse-std"]
    logged = dict(p1_csls=pair["variant_c"]["p1_csls"], n_shared=pair["variant_c"]["n_shared"])
    src_kv = A.load_kv(A.ERA_DIR / a.src / "full.kv")
    tkv = A.load_kv(A.ERA_DIR / "enmod" / "full.kv")
    te, _ = A.load_seed_dict(A._abs(a.std_test), a.std_order, a.script)
    usable = [(x, y) for x, y in te if x in src_kv.key_to_index and y in tkv.key_to_index]
    gold = A.gold_map(usable)
    test_w = list(dict.fromkeys(x for x, _ in usable))
    vc_src = A.load_vec_normalised(A._abs(a.variant_c_src), a.variant_c_limit, a.script)
    vc_tgt = A.load_vec_normalised(A._abs(a.variant_c_tgt), a.variant_c_limit, "latin")
    cov = [w for w in test_w if w in vc_src.key_to_index
           and any(e in vc_tgt.key_to_index for e in gold[w])]
    gold_c = {w: {e for e in gold[w] if e in vc_tgt.key_to_index} for w in cov}
    hit_nn, hit_cs, cs_w, nn_w, _ = variant_c_detail(vc_src, vc_tgt, cov, gold_c, a.pool)
    ref_nn, ref_cs, _ = A.bli_hits(vc_src, vc_tgt, None, cov, gold_c, a.pool)
    if not (np.array_equal(ref_cs, hit_cs) and np.array_equal(ref_nn, hit_nn)):
        raise SystemExit("ABORT: detail path disagrees with align.bli_hits")
    got = dict(p1_csls=round(float(hit_cs.mean()), 4), n_shared=len(cov))
    return a, side, logged, got, (vc_src, cov, gold_c, hit_cs, cs_w, nn_w)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--logged", default=LOGGED)
    ap.add_argument("--topn", type=int, default=50)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args(argv)
    a, side, logged, got, parts = reproduce(A._abs(args.logged))
    if got != logged:
        print(f"MISMATCH: logged {logged} vs recomputed {got}; not writing. Stop, report.")
        return 2
    print(f"[misses] reproduced {got} == logged", flush=True)
    vc_src, cov, gold_c, hit_cs, cs_w, nn_w = parts
    rows = top_misses(vc_src, cov, gold_c, hit_cs, cs_w, nn_w, args.topn)
    out = A._abs(args.out)
    A.write_csv(out, rows)
    w = A._abs(a.align_dir) / "W_esmod_to_enmod.npz"
    w_sha = hashlib.sha256(w.read_bytes()).hexdigest() if w.exists() else None
    A.write_sidecar(out, rows, extra=dict(
        variant_tag="S-5 Variant C top-N CSLS misses, MUSE es-en 5000-6500",
        reproduces=dict(sidecar=args.logged, sha256_csv=side["extra"]["sha256_csv"], logged=logged,
                        recomputed=got, exact_match=True),
        n_misses_total=int((~hit_cs).sum()), n_listed=len(rows),
        order="misses by Variant C source-vocab rank (most frequent first)",
        a_refit_W=dict(path=A._rel(w), sha256=w_sha,
                       sha_ok=bool(w_sha and w_sha.startswith(W_SHA_PREFIX)),
                       note="recorded only; Variant C is pre-aligned (W = identity)"),
        caveat="label only (inflection mismatch); cannot change the logged score"),
        embeddings=["models/era/esmod", "models/era/enmod", a.variant_c_src, a.variant_c_tgt],
        seed_dictionary=[a.std_train, a.std_test])
    print(f"[misses] wrote {out} ({len(rows)} rows; {int((~hit_cs).sum())} misses total)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
