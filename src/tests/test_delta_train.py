"""Variant B toy tests: init, per-word freeze (lockf), pull-back, anchors ∩ test = ∅,
per-epoch BLI CSV + sidecar, resume, and b_anchors selection. Toy scale only (16-d,
~30k tokens, 1 worker); HOME/XDG/TMPDIR/JARVIS_HOME are redirected per test
(test-isolation); every artifact goes under tmp_path.

Run: "$NLP_PYTHON" -m pytest -q src/tests/test_delta_train.py
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import b_anchors as BA  # noqa: E402
import delta_train as DT  # noqa: E402

N_WORDS, N_TRAIN, N_TEST, DIM = 300, 200, 60, 16


@pytest.fixture(autouse=True)
def _private_env(tmp_path, monkeypatch):
    for k in ("HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
              "TMPDIR", "JARVIS_HOME"):
        d = tmp_path / "env" / k
        d.mkdir(parents=True)
        monkeypatch.setenv(k, str(d))
    # private HOME hides the global gitconfig; keep safe.directory for the repo
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "safe.directory")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", str(Path(__file__).resolve().parent.parent.parent))


@pytest.fixture
def toy(tmp_path):
    """EN KeyedVectors e0..e299 (+ e_dup), ES corpus over s0..s299, MUSE-style dicts."""
    from gensim.models import KeyedVectors
    rng = np.random.default_rng(0)
    en = KeyedVectors(vector_size=DIM)
    keys = [f"e{i}" for i in range(N_WORDS)] + ["e_dup"]
    en.add_vectors(keys, rng.normal(size=(len(keys), DIM)).astype(np.float32))
    en_p = tmp_path / "en.kv"
    en.save(str(en_p))
    p = 1.0 / np.arange(1, N_WORDS + 1) ** 0.8
    p /= p.sum()
    with open(tmp_path / "es.txt", "w") as fh:
        for _ in range(1500):
            fh.write(" ".join(f"s{i}" for i in rng.choice(N_WORDS, 20, p=p)) + "\n")
    tr = [f"s{i} e{i}" for i in range(N_TRAIN)] + ["s0 e_dup", "s1 e_dup"]  # s0, s1 not 1-to-1
    te = [f"s{i} e{i}" for i in range(N_TRAIN, N_TRAIN + N_TEST)]
    (tmp_path / "tr.txt").write_text("\n".join(tr) + "\n")
    (tmp_path / "te.txt").write_text("\n".join(te) + "\n")
    return tmp_path


def _argv(t, arm, seed=1, epochs=1, extra=()):
    return ["train", "--arm", arm, "--seed", str(seed), "--corpus", str(t / "es.txt"),
            "--bootstrap-tokens", "0", "--en-kv", str(t / "en.kv"),
            "--train-dict", str(t / "tr.txt"), "--test-dict", str(t / "te.txt"),
            "--out-root", str(t / "models"), "--eval-dir", str(t / "eval"),
            "--dim", str(DIM), "--min-count", "1", "--sample", "0", "--workers", "1",
            "--epochs", str(epochs), "--pool", "1000", "--slim-top", "50", *extra]


def _rows(p):
    with open(p) as fh:
        return list(csv.DictReader(fh))


def test_one_to_one_and_init_map_exclude_test():
    pairs = [("a", "x"), ("a", "y"), ("b", "z"), ("c", "z"), ("d", "w"), ("t", "v")]
    assert DT.one_to_one(pairs) == {"d": "w", "t": "v"}
    assert DT.one_to_one(pairs, "es-unique") == {"b": "z", "c": "z", "d": "w", "t": "v"}
    m, st = DT.init_map({"d": 0, "t": 1}, {"w": 0, "v": 1}, pairs, [("t", "v")])
    assert m == {"d": "w"} and st["n_dropped_test_overlap"] == 1


def test_assert_disjoint_raises():
    with pytest.raises(SystemExit, match="anchors ∩ test"):
        DT.assert_disjoint(["a", "b"], {"b"}, "anchors")
    DT.assert_disjoint(["a"], {"b"}, "anchors")


def test_pull_back_halfway():
    v = np.ones((4, 3), np.float32)
    DT.pull_back(v, np.array([1, 3]), np.zeros((2, 3), np.float32), 0.5)
    assert np.allclose(v[[0, 2]], 1.0) and np.allclose(v[[1, 3]], 0.5)


def test_frozen_vectors_unchanged_after_one_epoch(toy):
    """The If-regress gate: lockf-frozen anchors are bit-identical to their init
    after an epoch while unfrozen initialised words move."""
    from gensim.models import KeyedVectors
    anchors = [f"s{i}" for i in range(10, 60)]
    (toy / "anc.txt").write_text("# toy\n" + "\n".join(f"{w}\tx" for w in anchors) + "\n")
    DT.main(_argv(toy, "B1i", extra=["--anchors", str(toy / "anc.txt"), "--min-anchors", "0"]))
    rd = toy / "models" / "B1i_s1"
    z = np.load(rd / "init.npz")
    init = dict(zip([str(w) for w in z["words"]], z["vectors"]))
    en = KeyedVectors.load(str(toy / "en.kv"))
    f = json.loads(str(z["init_scale"]))["factor"]
    assert np.allclose(init["s10"], en["e10"] * f, atol=1e-6)  # scaled copy of EN translation
    assert "s0" not in init and f"s{N_TRAIN}" not in init     # not 1-to-1 / held-out test
    fin = KeyedVectors.load(str(rd / "final.kv"))
    for w in anchors:
        assert np.array_equal(fin[w], init[w]), w
    moved = [w for w in init if w not in anchors and not np.array_equal(fin[w], init[w])]
    assert len(moved) > 100
    rows = _rows(toy / "eval" / "bli_B1i_s1.csv")
    assert [int(r["epoch"]) for r in rows] == [0, 1]
    assert float(rows[-1]["anchor_max_abs_shift"]) == 0.0 and rows[-1]["final"] == "True"
    assert rows[-1]["map"] == "identity-enmod-frame" and rows[-1]["n_anchored"] == "50"
    side = json.loads((toy / "eval" / "bli_B1i_s1.provenance.json").read_text())
    assert side["extra"]["format_version"] == DT.FORMAT_VERSION
    assert side["extra"]["anchors_sha"] == DT.sha256_words(anchors)
    assert side["extra"]["anchor_count"]["label"].startswith("below-floor")
    assert side["extra"]["anchor_count"]["in_target"] is False
    assert side["embeddings"][0]["sha256"]


def test_b0_is_not_frozen_and_a_is_random_init(toy):
    from gensim.models import KeyedVectors
    DT.main(_argv(toy, "B0"))
    DT.main(_argv(toy, "A"))
    en = KeyedVectors.load(str(toy / "en.kv"))
    zb = np.load(toy / "models" / "B0_s1" / "init.npz")
    za = np.load(toy / "models" / "A_s1" / "init.npz")
    assert bool(zb["copied"]) and not bool(za["copied"])
    assert not np.allclose(za["vectors"][0], en[str(za["en"][0])])
    fin = KeyedVectors.load(str(toy / "models" / "B0_s1" / "final.kv"))
    assert not np.array_equal(fin["s10"], en["e10"])
    ra = _rows(toy / "eval" / "bli_A_s1.csv")
    assert ra[-1]["map"] == "procrustes-muse0-5000" and ra[-1]["p1_csls"] == ra[-1]["p1_csls_refit"]


def test_anchor_in_test_aborts_before_training(toy):
    (toy / "anc.txt").write_text(f"s10\ns{N_TRAIN + 1}\n")
    with pytest.raises(SystemExit, match="anchors ∩ test"):
        DT.main(_argv(toy, "B1ii", extra=["--anchors", str(toy / "anc.txt")]))
    assert not (toy / "models" / "B1ii_s1" / "init.npz").exists()


def test_ball_freezes_every_init_word_and_b1ii_pulls(toy):
    from gensim.models import KeyedVectors
    DT.main(_argv(toy, "Ball"))
    z = np.load(toy / "models" / "Ball_s1" / "init.npz")
    fin = KeyedVectors.load(str(toy / "models" / "Ball_s1" / "final.kv"))
    assert all(np.array_equal(fin[str(w)], v) for w, v in zip(z["words"], z["vectors"]))
    (toy / "anc.txt").write_text("s10\ns11\n")
    DT.main(_argv(toy, "B1ii", extra=["--anchors", str(toy / "anc.txt"), "--pull-beta", "1.0",
                                      "--min-anchors", "0"]))
    z = np.load(toy / "models" / "B1ii_s1" / "init.npz")
    init = dict(zip([str(w) for w in z["words"]], z["vectors"]))
    fin = KeyedVectors.load(str(toy / "models" / "B1ii_s1" / "final.kv"))
    assert np.allclose(fin["s10"], init["s10"]) and not np.allclose(fin["s12"], init["s12"])


def test_crash_after_epoch_resumes_and_merge(toy, monkeypatch):
    real = DT.save_slim

    def boom(wv, extra, top, path):
        if path.name == "e2.kv":
            raise RuntimeError("simulated kill")
        return real(wv, extra, top, path)
    monkeypatch.setattr(DT, "save_slim", boom)
    with pytest.raises(RuntimeError):
        DT.main(_argv(toy, "B0", epochs=2))
    rd = toy / "models" / "B0_s1"
    assert json.loads((rd / "run.ckpt.json").read_text())["epochs_done"] == 1
    monkeypatch.setattr(DT, "save_slim", real)
    DT.main(_argv(toy, "B0", epochs=2))
    rows = _rows(toy / "eval" / "bli_B0_s1.csv")
    assert [int(r["epoch"]) for r in rows] == [0, 1, 2]
    assert (rd / "final.kv").exists() and not (rd / "run.ckpt.json").exists()
    assert (rd / "e1.kv").exists() and (rd / "e2.kv").exists()
    DT.main(_argv(toy, "B0", epochs=2))                       # finished -> skip, no rerun
    out = DT.main(["merge", "--eval-dir", str(toy / "eval"), "--out", str(toy / "merged.csv")])
    assert len(_rows(out)) == 3
    side = json.loads((toy / "merged.provenance.json").read_text())
    assert side["extra"]["final_epoch_p1_csls_by_arm"]["B0"]["n_seeds"] == 1


def test_bootstrap_draw_shared_across_arms(toy):
    a = _argv(toy, "B0")
    a[a.index("--bootstrap-tokens") + 1] = "20000"
    DT.main(a)
    b = _argv(toy, "A")
    b[b.index("--bootstrap-tokens") + 1] = "20000"
    DT.main(b)
    mb = json.loads((toy / "models" / "B0_s1" / "meta.json").read_text())
    ma = json.loads((toy / "models" / "A_s1" / "meta.json").read_text())
    assert mb["boot_reused"] is False and ma["boot_reused"] is True
    assert mb["vocab_size"] == ma["vocab_size"] and mb["boot_bytes"] == ma["boot_bytes"]


def test_residuals_ignore_global_rotation():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 8)).astype(np.float32)
    Q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    Y = X @ Q.astype(np.float32)
    Y[0] = rng.normal(size=8)
    r = BA.residuals(Y, X)
    assert r[0] > 0.5 and np.median(r[1:]) < 0.05


def test_select_anchors_rules():
    en = {w: w.upper() for w in "abcdef"}
    s1 = {"a": (600, 0.1, True), "b": (600, 0.9, True), "c": (100, 0.1, True),
          "d": (700, 0.2, False), "e": (800, 0.15, True), "f": (900, 0.3, True)}
    s2 = dict(s1, e=(800, 0.95, True))
    rows, move, mnn, _ = BA.select_anchors([s1, s2], en, (500, 20000), 0.5, 2, 10)
    assert move == ["a"]          # c out of band, d not mnn, b/e/f above a seed median
    assert "c" not in mnn and "d" not in mnn and set(mnn) == {"a", "b", "e", "f"}
    _, move1, _, _ = BA.select_anchors([s1, s2], en, (500, 20000), 1.0, 2, 1)
    assert move1 == ["a"]                                     # target_max keeps lowest residual


def test_b_anchors_cli_on_toy_b0(toy):
    for s in (1, 2):
        DT.main(_argv(toy, "B0", seed=s))
    prov = BA.main(["--out-root", str(toy / "models"), "--en-kv", str(toy / "en.kv"),
                    "--train-dict", str(toy / "tr.txt"), "--test-dict", str(toy / "te.txt"),
                    "--band", "1", "1000", "--residual-quantile", "1.0", "--mnn-min-seeds", "0",
                    "--pool", "1000"])
    ad = toy / "models" / "anchors"
    move = DT.read_anchor_file(ad / "anchors_movement.txt")
    assert prov["counts"]["n_seeds"] == 2 and len(move) == prov["counts"]["n_movement"] > 0
    assert prov["lists"]["anchors_movement"]["sha256_words"] == DT.sha256_words(move)
    assert not set(move) & {f"s{i}" for i in range(N_TRAIN, N_TRAIN + N_TEST)}
    assert (ad / "anchor_residuals.provenance.json").exists()


def test_scale_init_keeps_cosines_and_hits_target_norm():
    rng = np.random.default_rng(2)
    src = (rng.normal(size=(500, DIM)) * rng.uniform(0.5, 6, size=(500, 1))).astype(np.float32)
    out, rec = DT.scale_init(src, 1.2)
    u = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)  # noqa: E731
    assert np.allclose(u(out) @ u(out).T, u(src) @ u(src).T, atol=1e-5)
    assert abs(np.linalg.norm(out, axis=1).mean() - 1.2) < 1e-5
    assert abs(rec["post_mean_norm"] - 1.2) < 1e-5 and rec["scaled"]
    assert np.isclose(rec["factor"], 1.2 / np.linalg.norm(src, axis=1).mean())
    assert np.allclose(out, src * rec["factor"], atol=1e-6)   # one global scalar
    raw, rr = DT.scale_init(src, 0)
    assert raw is src and rr["factor"] == 1.0 and not rr["scaled"]


def test_b0_scaled_default_vs_b0_raw_sidecars(toy):
    from gensim.models import KeyedVectors
    DT.main(_argv(toy, "B0"))
    DT.main(_argv(toy, "B0", extra=["--init-scale-norm", "0", "--tag", "B0raw_s1"]))
    en = KeyedVectors.load(str(toy / "en.kv"))
    zs = np.load(toy / "models" / "B0_s1" / "init.npz")
    zr = np.load(toy / "models" / "B0raw_s1" / "init.npz")
    assert list(zs["words"]) == list(zr["words"])
    assert abs(np.linalg.norm(zs["vectors"], axis=1).mean() - 1.2) < 1e-4
    assert np.array_equal(zr["vectors"][0], en[str(zr["en"][0])])
    u = lambda m: m / np.linalg.norm(m, axis=1, keepdims=True)  # noqa: E731
    assert np.allclose(u(zs["vectors"]) @ u(zs["vectors"]).T,
                       u(zr["vectors"]) @ u(zr["vectors"]).T, atol=1e-5)
    ss = json.loads((toy / "eval" / "bli_B0_s1.provenance.json").read_text())["extra"]
    sr = json.loads((toy / "eval" / "bli_B0raw_s1.provenance.json").read_text())["extra"]
    assert ss["init_scale"]["target_mean_norm"] == 1.2 and ss["init_scale"]["scaled"]
    assert ss["init_scale"]["pre_mean_norm"] > 3 and abs(ss["init_scale"]["post_mean_norm"] - 1.2) < 1e-4
    assert sr["init_scale"]["factor"] == 1.0 and not sr["init_scale"]["scaled"]
    assert ss["init_stats"]["one_to_one_mode"] == "es-unique"
    meta = json.loads((toy / "models" / "B0_s1" / "meta.json").read_text())
    assert meta["init_scale"] == ss["init_scale"] and meta["variant"] == "B0"
    assert _rows(toy / "eval" / "bli_B0raw_s1.csv")[-1]["variant"] == "B0-raw"
    DT.main(["merge", "--eval-dir", str(toy / "eval"), "--out", str(toy / "merged.csv")])
    summ = json.loads((toy / "merged.provenance.json").read_text())["extra"][
        "final_epoch_p1_csls_by_arm"]
    assert summ["B0"]["n_seeds"] == 1 and summ["B0-raw"]["n_seeds"] == 1   # never pooled
    # b_anchors refuses to mix a raw ablation into the anchor sources
    with pytest.raises(SystemExit, match="mix init scales"):
        BA.main(["--runs", str(toy / "models" / "B0_s1"), str(toy / "models" / "B0raw_s1"),
                 "--en-kv", str(toy / "en.kv"), "--train-dict", str(toy / "tr.txt"),
                 "--test-dict", str(toy / "te.txt"), "--out-dir", str(toy / "anc"),
                 "--pool", "1000"])


@pytest.mark.parametrize("n,in_target,label", [
    (0, False, "below-floor"), (499, False, "below-floor"),
    (500, True, "under PLAN's few-thousand"), (1999, True, "under PLAN's few-thousand"),
    (2000, True, "in-target"), (5000, True, "in-target"), (5001, False, "above-target")])
def test_anchor_count_labels(n, in_target, label):
    r = DT.anchor_count_label(n)
    assert r["in_target"] is in_target and r["label"].startswith(label) and r["n_anchors"] == n


def test_b1_below_500_anchors_aborts_before_training(toy):
    (toy / "anc.txt").write_text("\n".join(f"s{i}" for i in range(10, 60)) + "\n")
    with pytest.raises(SystemExit, match="no B1 launch"):
        DT.main(_argv(toy, "B1i", extra=["--anchors", str(toy / "anc.txt")]))
    assert not (toy / "models" / "B1i_s1" / "init.npz").exists()


def test_select_anchors_keeps_one_es_per_en():
    en = {"a": "X", "b": "X", "c": "Y"}
    s = {"a": (600, 0.2, True), "b": (600, 0.1, True), "c": (600, 0.3, True)}
    rows, move, mnn, _ = BA.select_anchors([s], en, (500, 20000), 1.0, 0, 10)
    assert move == ["b", "c"] and mnn == ["b", "c"]
    assert [r["es"] for r in rows if r["sel_mutualnn"]] == ["b", "c"]


def test_b1i_459_override_own_variant_and_unpooled(toy):
    (toy / "anc.txt").write_text("\n".join(f"s{i}" for i in range(10, 60)) + "\n")
    base = ["--anchors", str(toy / "anc.txt"), "--min-anchors", "0"]
    DT.main(_argv(toy, "B1i", extra=base + ["--variant-label", "B1i-459", "--tag", "B1i459_s1"]))
    DT.main(_argv(toy, "B1i", extra=["--anchors", str(toy / "anc.txt"), "--min-anchors", "10"]))
    r = _rows(toy / "eval" / "bli_B1i459_s1.csv")
    assert r[-1]["variant"] == "B1i-459" and r[-1]["arm"] == "B1i"
    ex = json.loads((toy / "eval" / "bli_B1i459_s1.provenance.json").read_text())["extra"]
    assert ex["min_anchors_override"] == 0 and ex["gating"] is False
    out = DT.merge(DT.build_parser().parse_args(
        ["merge", "--eval-dir", str(toy / "eval"), "--out", str(toy / "m.csv")]))
    sm = json.loads(Path(str(out).replace(".csv", ".provenance.json")).read_text())[
        "extra"]["final_epoch_p1_csls_by_arm"]
    assert sm["B1i-459"]["n_seeds"] == 1 and sm["B1i"]["n_seeds"] == 1


def test_start_stamp_reflects_start_time_code(tmp_path):
    """the stamp is taken at process start; editing the script afterwards must not change it."""
    import subprocess
    script = tmp_path / "toy_run.py"
    src_dir = str(Path(__file__).resolve().parent.parent)
    script.write_text(
        f"import sys, json, subprocess\nsys.path.insert(0, {src_dir!r})\nimport provstamp\n"
        "from pathlib import Path\nstamp = provstamp.start_stamp()\n"
        "Path(__file__).write_text(Path(__file__).read_text() + '\\n# edited mid-run\\n')\n"
        "now = subprocess.run(['git','hash-object',__file__],capture_output=True,text=True).stdout.strip()\n"
        "print(json.dumps(dict(stamp=stamp, now=now, file=__file__)))\n")
    out = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=True)
    r = json.loads(out.stdout.strip().splitlines()[-1])
    blob = r["stamp"]["start_source_blobs"][r["file"]]
    assert len(blob) == 40 and blob != r["now"]
    assert len(r["stamp"]["start_git_hash"]) == 40 and "start_git_dirty" in r["stamp"]
    assert DT.provstamp.start_stamp()["start_source_blobs"].get("src/delta_train.py")
