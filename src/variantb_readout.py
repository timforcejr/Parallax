"""steps 4-5 readout: B0 movement list, degradation-curve figure, descriptive movement-vs-drift Spearman.

Inputs : outputs/eval/variantB_bli_epochs.csv (merged), models/variantB/anchors/anchor_residuals.csv,
         ESmod/ENmod full.kv + W and links.
Outputs: outputs/eval/variantB_movement.csv (+ .provenance.json), outputs/eval/figures/variantB_curve.png
         (+ .provenance.json), outputs/eval/variantB_movement_drift.csv (one-row Spearman, +sidecar).
The Spearman is PROVISIONAL and descriptive; it gates nothing.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import OUTPUTS_EVAL, MODELS, REPO_ROOT  # noqa: E402

EPOCHS = OUTPUTS_EVAL / "variantB_bli_epochs.csv"
RESID = MODELS / "variantB" / "anchors" / "anchor_residuals.csv"
FIG = OUTPUTS_EVAL / "figures" / "variantB_curve.png"
MOVE = OUTPUTS_EVAL / "variantB_movement.csv"
MOVE_DRIFT = OUTPUTS_EVAL / "variantB_movement_drift.csv"
BANDS = [(0, 500, "<500"), (500, 2000, "500-2k"), (2000, 5000, "2k-5k"), (5000, 20000, "5k-20k"),
         (20000, 10**9, ">20k")]
NONGATING = {"B1i-459", "B0-raw", "Ball", "B1ii"}  # drawn dashed/labelled; B1ii non-gating per 
GATING = {"A": "A-matched (comparator)", "B0": "B0 (unanchored)", "B1i": "B1(i) mutual-NN anchors"}
LABEL = "PROVISIONAL"


def freq_band(rank: float) -> str:
    for lo, hi, name in BANDS:
        if lo <= rank < hi:
            return name
    return "NA"


def movement_table(resid: pd.DataFrame) -> pd.DataFrame:
    """B0 movement list: ES word, EN init word, mean residual over seeds, seed SD, freq band, ranked high->low."""
    r = resid.copy()
    r["rank_mean"] = r[["rank_s1", "rank_s2", "rank_s3"]].mean(axis=1)
    r["freq_band"] = r["rank_mean"].map(freq_band)
    cols = ["es", "en", "residual_mean", "residual_sd", "residual_s1", "residual_s2", "residual_s3",
            "rank_mean", "freq_band", "sel_mutualnn", "sel_movement"]
    out = r[cols].sort_values("residual_mean", ascending=False).reset_index(drop=True)
    out.insert(0, "movement_rank", np.arange(1, len(out) + 1))
    return out


def per_word_mean(words: list, values) -> dict:
    """Mean of finite `values` per word (links -> per-ES-word drift)."""
    acc: dict = {}
    for w, v in zip(words, values):
        if np.isfinite(v):
            acc.setdefault(w, []).append(float(v))
    return {w: float(np.mean(v)) for w, v in acc.items()}


def spearman_join(move: pd.DataFrame, drift: dict) -> dict:
    from scipy.stats import spearmanr
    m = move[move["es"].isin(drift)]
    x, y = m["residual_mean"].to_numpy(), np.array([drift[w] for w in m["es"]])
    if len(m) < 3:
        return dict(n_words=len(m), spearman=float("nan"), p=float("nan"))
    rho, p = spearmanr(x, y)
    return dict(n_words=int(len(m)), spearman=float(rho), p=float(p))


def curve_figure(df: pd.DataFrame, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 5))
    for v, g in df.groupby("variant"):
        m = g.groupby("epoch")["p1_csls"].agg(["mean", "min", "max"])
        gating = v in GATING
        ax.plot(m.index, m["mean"], marker="o", lw=2 if gating else 1.2, ls="-" if gating else "--",
                label=(GATING[v] if gating else f"{v} (non-gating, descriptive)")
                + (f", n={g.seed.nunique()}" if g.seed.nunique() > 1 else ", 1 seed"))
        if g.seed.nunique() > 1:
            ax.fill_between(m.index, m["min"], m["max"], alpha=0.15)
    ax.set_xlabel("epoch (0 = init)"); ax.set_ylabel("CSLS P@1 (MUSE es-en 5000-6500 held out)")
    ax.set_title("Variant B: per-epoch BLI by arm (band = seed min-max)")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(out, dpi=130); plt.close(fig)


def drift_by_word() -> tuple[dict, dict]:
    """instrument: ESmod/ENmod full.kv + canonical W on content links; mean per-link `drift`."""
    import measure as M
    es = M.load_kv_space(M.ERA_DIR / "esmod" / "full.kv", "esmod/full")
    en = M.load_kv_space(M.ERA_DIR / "enmod" / "full.kv", "enmod/full")
    W = np.load(M.W_PATH, allow_pickle=False)["W"]
    muse = M.load_muse()
    links, info = M.load_links("eflomal")
    ls = M.link_stats(es, en, W, links, M.dict_top(muse, en))
    return per_word_mean([l[2] for l in links], ls.values["drift"]), info


def _sidecar(path: Path, rows: list, prov: dict) -> None:
    import measure as M
    M.write_sidecar(path, rows, prov)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--skip-drift", action="store_true", help="skip the (slower) drift Spearman")
    a = ap.parse_args(argv)
    import measure as M
    df = pd.read_csv(EPOCHS)
    mv = movement_table(pd.read_csv(RESID))
    mv.to_csv(MOVE, index=False)
    emb = [str(MODELS / "variantB" / f"B0_s{s}" / "final.kv") for s in (1, 2, 3)]
    base = dict(directive="", label=LABEL,
                inputs=dict(anchor_residuals=dict(path=M._rel(RESID), sha256=M.sha256_file(RESID)),
                            epochs=dict(path=M._rel(EPOCHS), sha256=M.sha256_file(EPOCHS))),
                embeddings=None)
    from align import embedding_records
    base["embeddings"] = embedding_records(emb)
    _sidecar(MOVE, mv.to_dict("records"), dict(base, table="B0 movement-ranked list (residual vs scaled init)"))
    curve_figure(df, FIG)
    import hashlib
    fig_sha = hashlib.sha256(FIG.read_bytes()).hexdigest()
    FIG.with_suffix(".provenance.json").write_text(__import__("json").dumps(
        dict(base, output=M._rel(FIG), output_sha256=fig_sha, eval_script=M._rel(Path(__file__))), indent=2, default=str))
    print(f"[readout] wrote {M._rel(MOVE)}, {M._rel(FIG)}")
    if not a.skip_drift:
        drift, info = drift_by_word()
        res = spearman_join(mv, drift)
        row = dict(res, statistic="spearman", label=LABEL,
                   n_links=info["n_content_links"], n_drift_words=len(drift), gating=False)
        pd.DataFrame([row]).to_csv(MOVE_DRIFT, index=False)
        _sidecar(MOVE_DRIFT, [row], dict(base, directive="", drift_source="instrument recomputed per word"))
        print(f"[readout] spearman {res}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
