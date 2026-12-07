"""checkpoint/resume: fast unit tests + a `--full` kill-and-resume experiment.

    pytest src/tests/test_train_embed_resume.py            # fast (no training)
    python src/tests/test_train_embed_resume.py --full \
        --corpus /path/small.txt --epochs 4 --workers 9    # real kill/resume run
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import train_embed  # noqa: E402

REPO = Path(__file__).resolve().parents[2]


# --- fast unit tests --------------------------------------------------------
def test_alpha_windows_tile_the_single_call_schedule():
    a, m, E = 0.025, 0.0001, 10
    w = [train_embed.alpha_window(e, E, a, m) for e in range(E)]
    assert w[0][0] == a
    assert abs(w[-1][1] - m) < 1e-12
    for i in range(E - 1):                      # contiguous, no LR jump
        assert abs(w[i][1] - w[i + 1][0]) < 1e-15
    step = {round(s - e, 12) for s, e in w}     # one constant linear step
    assert len(step) == 1


def test_checkpoint_roundtrip_and_prune(tmp_path):
    class Fake:
        def save(self, p):
            Path(p).write_text("model")
    st = {"signature": "sig", "epochs_done": 1}
    train_embed.save_checkpoint(Fake(), tmp_path, "t", st)
    st["epochs_done"] = 2
    train_embed.save_checkpoint(Fake(), tmp_path, "t", st)
    assert sorted(p.name for p in tmp_path.glob("t.ckpt-e*")) == ["t.ckpt-e2"]
    state = json.loads((tmp_path / "t.ckpt.json").read_text())
    assert state["epochs_done"] == 2 and state["dir"] == "t.ckpt-e2"
    assert train_embed.load_checkpoint(tmp_path, "t", "other-sig") == (None, None)
    train_embed.clear_checkpoint(tmp_path, "t")
    assert not list(tmp_path.glob("t.ckpt*"))


# --- full kill-and-resume experiment ---------------------------------------
def _cmd(py, corpus, tag, epochs, workers, seed):
    return [py, "-u", str(REPO / "src/train_embed.py"), "--corpus", str(corpus),
            "--cell", "_test", "--tag", tag, "--epochs", str(epochs),
            "--workers", str(workers), "--seed", str(seed)]


def _run(cmd, log: Path):
    with open(log, "w") as fh:
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True, cwd=REPO)


def _jaccard10(kv_a, kv_b, n_words=100):
    words = [w for w in kv_a.index_to_key[:n_words] if w in kv_b.key_to_index]
    tot = 0.0
    for w in words:
        A = {x for x, _ in kv_a.most_similar(w, topn=10)}
        B = {x for x, _ in kv_b.most_similar(w, topn=10)}
        tot += len(A & B) / len(A | B)
    return tot / len(words), len(words)


def full(corpus: Path, epochs: int, workers: int, logdir: Path):
    py = sys.executable
    logdir.mkdir(parents=True, exist_ok=True)
    outdir = train_embed.ERA_DIR / "_test"

    _run(_cmd(py, corpus, "res_a", epochs, workers, 7), logdir / "res_a.log")
    _run(_cmd(py, corpus, "res_seed8", epochs, workers, 8), logdir / "res_seed8.log")

    # (b) kill after epoch 2, then resume with the identical command
    log = logdir / "res_b.log"
    with open(log, "w") as fh:
        p = subprocess.Popen(_cmd(py, corpus, "res_b", epochs, workers, 7),
                             stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
        while p.poll() is None:
            if "checkpoint epoch 2 written" in log.read_text():
                os.kill(p.pid, signal.SIGKILL)
                break
            time.sleep(2)
        p.wait()
    killed_at = json.loads((outdir / "res_b.ckpt.json").read_text())["epochs_done"]
    log2 = logdir / "res_b_resumed.log"
    _run(_cmd(py, corpus, "res_b", epochs, workers, 7), log2)

    from gensim.models import KeyedVectors
    kv = {t: KeyedVectors.load(str(outdir / f"{t}.kv")) for t in ("res_a", "res_b", "res_seed8")}
    j_res, n = _jaccard10(kv["res_a"], kv["res_b"])
    j_seed, _ = _jaccard10(kv["res_a"], kv["res_seed8"])

    def alphas(text):
        return [l.split("alpha=")[1].strip() for l in text.splitlines() if "epoch" in l and "alpha=" in l]
    sched_a, sched_b = alphas((logdir / "res_a.log").read_text()), \
        alphas(log.read_text()) + alphas(log2.read_text())
    ck = [float(l.split("written in")[1].split("s")[0])
          for l in (logdir / "res_a.log").read_text().splitlines() if "written in" in l]
    ep = [float(l.split("done in")[1].split("s")[0])
          for l in (logdir / "res_a.log").read_text().splitlines() if "done in" in l]
    resumed = [l for l in log2.read_text().splitlines() if "resumed from epoch" in l]
    print(json.dumps({
        "killed_after_epoch": killed_at, "resumed_line": resumed[:1],
        "lr_schedule_identical": sched_a == sched_b, "sched": sched_b,
        "jaccard10_a_vs_resumed": round(j_res, 4),
        "jaccard10_a_vs_seed8": round(j_seed, 4), "n_words": n,
        "ckpt_write_sec": ck, "epoch_sec": ep,
        "kv_sizes": {t: len(v) for t, v in kv.items()},
    }, indent=2))
    assert sched_a == sched_b, "resumed LR schedule diverged"
    assert j_res >= j_seed, "resume noise exceeds seed-to-seed noise"


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--workers", type=int, default=9)
    ap.add_argument("--logdir", default=str(REPO / "logs/resume_test"))
    a = ap.parse_args()
    if a.full:
        full(Path(a.corpus), a.epochs, a.workers, Path(a.logdir))
