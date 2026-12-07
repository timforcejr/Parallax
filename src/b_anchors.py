"""data-driven anchor selection for Variant B1 from the B0 seeds
.

Per B0 seed (models/variantB/B0_s<k>/final.kv + init.npz):
  residual  fit orthogonal R: unit(final) -> unit(init) on every initialised word
            (Procrustes, so a global rotation of the space is not 'movement'), then
            residual(w) = || unit(final_w) R - unit(init_w) ||.
  rank      1-based frequency rank in that seed's ES vocabulary.
  mutual NN after B0: NN of the ES word in the ENmod pool is its dictionary
            translation AND that EN word's NN in the ES pool is the ES word (cosine;
            --mnn-frame identity = the B frame as scored, procrustes = after a refit on
            MUSE 0-5000).
Selection (movement list, primary): one-to-one init word present in every seed, rank in
--band in every seed, residual <= the seed's --residual-quantile of in-band residuals in
every seed, mutual NN in >= --mnn-min-seeds seeds (default all: the filter that
restores one-to-one over the es-unique init); each EN word is then kept once (lowest max
residual), so the list is one-to-one for any --mnn-min-seeds; if more than --target-max,
keep the lowest max-over-seeds residual. Count labelled per (500-5,000; < 2,000
'under PLAN's few-thousand'; < 500 = no B1 launch). Ablation: same minus the residual
filter (mutual-NN-only).
Held-out MUSE 5000-6500 source words are asserted absent from both lists.

Outputs (<out-dir>, default models/variantB/anchors/):
  anchors_movement.txt, anchors_mutualnn.txt   '<es>\\t<en>' per line, '#' header
  anchor_residuals.csv (+ .provenance.json)    per-word ranks/residuals/mnn per seed
  anchors.provenance.json                      list sha256 + counts + parameters
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import ensure_dir  # noqa: E402
from delta_train import (ANCHOR_PLAN_MIN, ANCHOR_TARGET, EN_KV, FORMAT_VERSION,  # noqa: E402
                         MUSE_TEST, MUSE_TRAIN, VB_DIR, _abs, anchor_count_label,
                         assert_disjoint, load_dicts, sha256_words)


def residuals(final_vecs: np.ndarray, init_vecs: np.ndarray) -> np.ndarray:
    from align import procrustes, unit
    Y, X = unit(final_vecs), unit(init_vecs)
    R = procrustes(Y, X)
    return np.linalg.norm(Y @ R - X, axis=1)


def _nn(Q: np.ndarray, M: np.ndarray, chunk: int = 2048) -> np.ndarray:
    out = np.empty(Q.shape[0], dtype=np.int64)
    for i in range(0, Q.shape[0], chunk):
        out[i:i + chunk] = (Q[i:i + chunk] @ M.T).argmax(axis=1)
    return out


def mutual_nn(es_kv, en_kv, pairs: list[tuple[str, str]], pool_n: int, W=None) -> np.ndarray:
    """Bool per (es, en) pair: mutual cosine NN between the ES vocab pool and ENmod pool."""
    from align import unit, vecs
    es_pool = list(dict.fromkeys(es_kv.index_to_key[:pool_n] + [a for a, _ in pairs]))
    en_pool = list(dict.fromkeys(en_kv.index_to_key[:pool_n] + [b for _, b in pairs]))
    E = unit(vecs(es_kv, es_pool))
    if W is not None:
        E = unit(E @ W)
    F = unit(vecs(en_kv, en_pool))
    ei = {w: i for i, w in enumerate(es_pool)}
    fi = {w: i for i, w in enumerate(en_pool)}
    qa = np.asarray([ei[a] for a, _ in pairs], dtype=np.int64)
    qb = np.asarray([fi[b] for _, b in pairs], dtype=np.int64)
    fwd = _nn(E[qa], F)
    bwd = _nn(F[qb], E)
    return (fwd == qb) & (bwd == qa)


def _one_per_en(rows: list[dict]) -> list[dict]:
    """rows already ordered best-first; keep the first ES word per EN word."""
    seen, out = set(), []
    for r in rows:
        if r["en"] not in seen:
            seen.add(r["en"])
            out.append(r)
    return out


def select_anchors(seeds: list[dict], en_of: dict, band: tuple[int, int], q: float,
                   mnn_min_seeds: int, target_max: int):
    """seeds: per seed {word: (rank, residual, mnn_bool)}. Returns (table rows,
    movement list, mutual-NN-only list), lists ordered by max residual ascending."""
    common = set(seeds[0])
    for s in seeds[1:]:
        common &= set(s)
    lo, hi = band
    thr = []
    for s in seeds:
        inb = [r for w, (rk, r, _) in s.items() if w in common and lo <= rk <= hi]
        thr.append(float(np.quantile(inb, q)) if inb else -np.inf)
    rows = []
    for w in sorted(common):
        ranks = [s[w][0] for s in seeds]
        res = [s[w][1] for s in seeds]
        mnn = [bool(s[w][2]) for s in seeds]
        in_band = all(lo <= rk <= hi for rk in ranks)
        low = all(r <= t for r, t in zip(res, thr))
        mnn_ok = sum(mnn) >= mnn_min_seeds
        rows.append(dict(es=w, en=en_of[w], **{f"rank_s{i+1}": rk for i, rk in enumerate(ranks)},
                         **{f"residual_s{i+1}": round(float(r), 6) for i, r in enumerate(res)},
                         **{f"mnn_s{i+1}": m for i, m in enumerate(mnn)},
                         residual_mean=round(float(np.mean(res)), 6),
                         residual_sd=round(float(np.std(res, ddof=1)), 6) if len(res) > 1 else "",
                         residual_max=round(float(np.max(res)), 6),
                         in_band=in_band, low_residual_all=low, mnn_ok=mnn_ok,
                         sel_movement=False, sel_mutualnn=in_band and mnn_ok))
    cand = _one_per_en(sorted((r for r in rows if r["in_band"] and r["low_residual_all"]
                               and r["mnn_ok"]), key=lambda r: (r["residual_max"], r["es"])))
    cand = cand[:target_max]
    for r in cand:
        r["sel_movement"] = True
    mnn_list = _one_per_en(sorted((r for r in rows if r["sel_mutualnn"]),
                                  key=lambda r: (r["residual_max"], r["es"])))
    keep = {r["es"] for r in mnn_list}
    for r in rows:
        r["sel_mutualnn"] = r["es"] in keep
    return rows, [r["es"] for r in cand], [r["es"] for r in mnn_list], thr


def write_list(path: Path, words: list[str], en_of: dict, header: str) -> None:
    path.write_text(f"# {header}\n" + "".join(f"{w}\t{en_of[w]}\n" for w in words),
                    encoding="utf-8")


def main(argv=None) -> dict:
    from align import fit_pair, load_kv, write_csv, write_sidecar
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", nargs="+", default=None, help="B0 run dirs (default B0_s*)")
    ap.add_argument("--out-root", default=str(VB_DIR))
    ap.add_argument("--out-dir", default=None, help="default <out-root>/anchors")
    ap.add_argument("--en-kv", default=str(EN_KV))
    ap.add_argument("--train-dict", default=str(MUSE_TRAIN))
    ap.add_argument("--test-dict", default=str(MUSE_TEST))
    ap.add_argument("--band", nargs=2, type=int, default=[500, 20_000])
    ap.add_argument("--residual-quantile", type=float, default=0.5)
    ap.add_argument("--mnn-min-seeds", type=int, default=None, help="default = all seeds")
    ap.add_argument("--mnn-frame", choices=("identity", "procrustes"), default="identity")
    ap.add_argument("--pool", type=int, default=200_000)
    ap.add_argument("--target-min", type=int, default=ANCHOR_TARGET[0])
    ap.add_argument("--target-max", type=int, default=ANCHOR_TARGET[1])
    args = ap.parse_args(argv)

    root = _abs(args.out_root)
    runs = [_abs(r) for r in args.runs] if args.runs else sorted(root.glob("B0_s*"))
    runs = [r for r in runs if (r / "final.kv").exists()]
    if not runs:
        raise SystemExit(f"ABORT: no finished B0 runs (final.kv) under {root}")
    out_dir = ensure_dir(_abs(args.out_dir) if args.out_dir else root / "anchors")
    en_kv = load_kv(_abs(args.en_kv))
    train_pairs, test_pairs = load_dicts(_abs(args.train_dict), _abs(args.test_dict))
    test_src = {a for a, _ in test_pairs}
    mnn_min = len(runs) if args.mnn_min_seeds is None else args.mnn_min_seeds

    seeds, en_of, run_recs, scales = [], {}, [], set()
    for rd in runs:
        meta = json.loads((rd / "meta.json").read_text())
        if meta.get("format_version") != FORMAT_VERSION or meta.get("arm") != "B0":
            raise SystemExit(f"ABORT: {rd} is not a {FORMAT_VERSION} B0 run")
        sc = (meta.get("init_scale") or {}).get("target_mean_norm")
        scales.add(sc)
        if len(scales) > 1:
            raise SystemExit(f"ABORT: B0 runs mix init scales {sorted(map(str, scales))} "
                             f"(B0-raw is an ablation, not an anchor source)")
        kv = load_kv(rd / "final.kv")
        z = np.load(rd / "init.npz")
        words, en = [str(w) for w in z["words"]], [str(e) for e in z["en"]]
        en_of.update(zip(words, en))
        fin = np.asarray(kv.vectors[[kv.key_to_index[w] for w in words]], dtype=np.float32)
        res = residuals(fin, z["vectors"])
        W = None
        if args.mnn_frame == "procrustes":
            W, _ = fit_pair(kv, en_kv, [(a, b) for a, b in train_pairs
                                        if a in kv.key_to_index and b in en_kv.key_to_index])
        mnn = mutual_nn(kv, en_kv, list(zip(words, en)), args.pool, W)
        seeds.append({w: (kv.key_to_index[w] + 1, float(r), bool(m))
                      for w, r, m in zip(words, res, mnn)})
        run_recs.append(dict(run=str(rd), seed=meta["seed"], n_init=len(words),
                             init_scale=meta.get("init_scale"), one_to_one=meta.get("one_to_one"),
                             mnn=int(mnn.sum()), median_residual=round(float(np.median(res)), 4)))
        print(f"[anchors] {rd.name}: init {len(words)}, mutual NN {int(mnn.sum())}, "
              f"median residual {np.median(res):.4f}", flush=True)

    rows, move, mnnl, thr = select_anchors(seeds, en_of, tuple(args.band),
                                           args.residual_quantile, mnn_min, args.target_max)
    assert_disjoint(move, test_src, "movement anchors")
    assert_disjoint(mnnl, test_src, "mutual-NN anchors")
    params = dict(band=args.band, residual_quantile=args.residual_quantile,
                  residual_thresholds=[round(t, 6) for t in thr], mnn_min_seeds=mnn_min,
                  mnn_frame=args.mnn_frame, pool=args.pool, target=[args.target_min, args.target_max])
    lists = {}
    for name, ws, desc in (("anchors_movement", move, "movement-selected (primary)"),
                           ("anchors_mutualnn", mnnl, "mutual-NN-only (ablation)")):
        p = out_dir / f"{name}.txt"
        write_list(p, ws, en_of, f"{desc}; {len(ws)} words; {json.dumps(params)}")
        lab = anchor_count_label(len(ws), (args.target_min, args.target_max), ANCHOR_PLAN_MIN)
        lists[name] = dict(path=str(p), n=len(ws), sha256_words=sha256_words(ws) if ws else None,
                           in_target=lab["in_target"], label=lab["label"])
    counts = dict(n_seeds=len(runs), n_common_init=len(rows),
                  n_in_band=sum(r["in_band"] for r in rows),
                  n_low_residual=sum(r["in_band"] and r["low_residual_all"] for r in rows),
                  n_mnn=sum(r["mnn_ok"] for r in rows),
                  n_movement=len(move), n_mutualnn=len(mnnl), anchors_in_test=0)
    csv_p = out_dir / "anchor_residuals.csv"
    write_csv(csv_p, rows)
    prov = dict(format_version=FORMAT_VERSION, directive="", params=params,
                counts=counts, lists=lists, runs=run_recs)
    write_sidecar(csv_p, rows, extra=prov, embeddings=[str(en_kv_p) for en_kv_p in
                                                       [_abs(args.en_kv)] + [r / "final.kv" for r in runs]],
                  seed_dictionary=[str(_abs(args.train_dict)), str(_abs(args.test_dict))])
    (out_dir / "anchors.provenance.json").write_text(json.dumps(prov, indent=2))
    if not lists["anchors_movement"]["in_target"]:
        print(f"[anchors] WARNING: {len(move)} movement anchors outside target "
              f"{args.target_min}-{args.target_max} (report to Planner)", flush=True)
    print(f"[anchors] movement list: {lists['anchors_movement']['label']}", flush=True)
    print(f"[anchors] {json.dumps(counts)}", flush=True)
    return prov


if __name__ == "__main__":
    main()
