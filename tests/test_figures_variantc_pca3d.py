"""Toy test for src/figures_variantc_pca3d.py under private HOME/XDG/TMP."""
import os, sys, tempfile
from pathlib import Path
_t = tempfile.mkdtemp()
os.environ.update(HOME=_t, XDG_CACHE_HOME=_t, XDG_CONFIG_HOME=_t, TMPDIR=_t, OMP_NUM_THREADS="2")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import measure, figures_variantc_pca3d as f


def sp(keys, seed):
    r = np.random.default_rng(seed)
    return measure.Space("t", keys, {k: i for i, k in enumerate(keys)}, r.normal(size=(len(keys), 8)).astype("float32"))


def test_pairs_and_fig():
    es = sp([f"e{i}" for i in range(40)], 0); en = sp([f"n{i}" for i in range(40)], 1)
    links = [("c", 0, f"e{i}", f"n{i}") for i in range(40) for _ in range(3)] + [("c", 0, "zz", "n1")]
    nt, ninv, sc, S, E = f.build_pairs(es, en, links)
    assert (nt, ninv, len(sc)) == (41, 40, 40)
    fig, pca, cos = f.make_fig(sc, S, E, n_show=3)
    assert len(fig.data) >= 4 and len(cos) == 40


if __name__ == "__main__":
    test_pairs_and_fig(); print("ok")
