"""— fastText skip-gram training per era cell, plus document-level bootstrap
resamples for confidence intervals.

One invocation = one model. `--bootstrap-tokens N` turns the run into a bootstrap
replicate: lines (pseudo-documents) of the clean corpus are resampled WITH
replacement to an N-token budget before training, so every replicate sees a
different draw of the same corpus (Antoniak & Mimno 2018).

Outputs, under `models/era/<cell>/` (gitignored, local only):
  <tag>.kv          KeyedVectors of the in-vocab word vectors (subword-composed)
  <tag>.meta.json   config + timings + guard readings
  <tag>.ft.model    full FastText model, only with --save-model (OOV lookup)
and an appended row in `models/era/<cell>/manifest.json`.

Example
-------
    python -u src/train_embed.py --corpus data/clean/en1600.txt --cell en1600 \
        --tag full --epochs 10 --workers 28 --save-model
    python -u src/train_embed.py --corpus data/clean/en1600.txt --cell en1600 \
        --tag boot00 --epochs 5 --bootstrap-tokens 100000000 --seed 100
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import MODELS, REPO_ROOT, ensure_dir  # noqa: E402

ERA_DIR = Path(MODELS) / "era"
BOOT_MAX_FILE = REPO_ROOT / "logs" / "boot_max.txt"


def boot_max() -> int:
    """Train bootstrap replicates with index < this (env BOOT_MAX > file > 5).
    Full-size models are never capped; higher indices stay queued, not deleted."""
    v = os.environ.get("BOOT_MAX") or (
        BOOT_MAX_FILE.read_text().split("#")[0].strip()
        if BOOT_MAX_FILE.exists() else "")
    try:
        return int(v)
    except ValueError:
        return 5


# --- bootstrap resampling ---------------------------------------------------
def index_corpus(corpus: Path, cache: Path) -> tuple[np.ndarray, np.ndarray]:
    """(byte offsets, token counts) per line, cached next to the corpus."""
    if cache.exists():
        z = np.load(cache)
        return z["offsets"], z["counts"]
    offsets, counts = [], []
    pos = 0
    with open(corpus, "rb") as fh:
        for raw in fh:
            offsets.append(pos)
            pos += len(raw)
            counts.append(raw.count(b" ") + 1)
    off = np.asarray(offsets, dtype=np.int64)
    cnt = np.asarray(counts, dtype=np.int32)
    ensure_dir(cache.parent)
    np.savez(cache, offsets=off, counts=cnt)
    return off, cnt


def write_bootstrap(corpus: Path, out: Path, n_tokens: int, seed: int) -> dict:
    """Resample lines with replacement to an n_tokens budget -> out."""
    cache = corpus.with_suffix(corpus.suffix + ".lineidx.npz")
    off, cnt = index_corpus(corpus, cache)
    rng = np.random.default_rng(seed)
    total = int(cnt.sum())
    if total == 0:
        raise SystemExit(f"ABORT: corpus {corpus} indexes to zero tokens")
    mean = total / len(cnt)
    n_draw = int(n_tokens / mean * 1.10) + 16
    picks = rng.integers(0, len(cnt), size=n_draw)
    keep = np.searchsorted(np.cumsum(cnt[picks]), n_tokens) + 1
    picks = picks[:keep]
    ensure_dir(out.parent)
    drawn = 0
    with open(corpus, "rb") as src, open(out, "wb") as dst:
        for i in picks:
            src.seek(int(off[i]))
            line = src.readline()
            dst.write(line)
            drawn += int(cnt[i])
    if drawn == 0:
        raise SystemExit("ABORT: bootstrap draw produced zero tokens")
    return {"boot_lines": int(len(picks)), "boot_tokens_drawn": drawn,
            "corpus_lines": int(len(cnt)), "corpus_tokens": total}


# --- checkpointing (crash/reboot resume) ------------------------------------
CKPT_VERSION = 1


def alpha_window(epoch_idx: int, epochs: int, alpha: float, min_alpha: float):
    """LR window for epoch `epoch_idx` (0-based) so that E calls of
    train(epochs=1, start_alpha, end_alpha) reproduce one train(epochs=E)
    linear decay from alpha to min_alpha."""
    step = (alpha - min_alpha) / epochs
    return alpha - step * epoch_idx, alpha - step * (epoch_idx + 1)


def run_signature(args, corpus: Path) -> str:
    """Hash of hyperparameters + corpus identity; a checkpoint is only reusable
    if this matches exactly."""
    import hashlib
    sig = {
        "v": CKPT_VERSION, "corpus": str(corpus), "corpus_bytes": corpus.stat().st_size,
        "cell": args.cell, "tag": args.tag, "dim": args.dim, "sg": 1,
        "min_count": args.min_count, "max_final_vocab": args.max_final_vocab,
        "window": args.window, "negative": args.negative, "sample": args.sample,
        "epochs": args.epochs, "seed": args.seed, "alpha": args.alpha,
        "min_alpha": args.min_alpha, "min_n": args.min_n, "max_n": args.max_n,
        "bucket": args.bucket, "bootstrap_tokens": args.bootstrap_tokens,
    }
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]


def _state_path(outdir: Path, tag: str) -> Path:
    return outdir / f"{tag}.ckpt.json"


def save_checkpoint(model, outdir: Path, tag: str, state: dict) -> float:
    """Atomic: model -> fresh dir (renamed into place), then the state JSON that
    points at it (os.replace). Older checkpoints are pruned only afterwards."""
    import shutil
    t0 = time.time()
    dest = outdir / f"{tag}.ckpt-e{state['epochs_done']}"
    tmpd = Path(str(dest) + ".tmp")
    for p in (dest, tmpd):
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)
    tmpd.mkdir(parents=True, exist_ok=True)
    model.save(str(tmpd / "model"))
    for f in sorted(tmpd.iterdir()):             # durable before the pointer flips
        fd = os.open(f, os.O_RDONLY)
        os.fsync(fd)
        os.close(fd)
    os.replace(tmpd, dest)                       # atomic rename onto a free name
    state = dict(state, version=CKPT_VERSION, dir=dest.name,
                 ckpt_write_sec=round(time.time() - t0, 1),
                 ckpt_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    sp = _state_path(outdir, tag)
    tmpj = sp.with_suffix(".json.tmp")
    tmpj.write_text(json.dumps(state, indent=2))
    os.replace(tmpj, sp)                         # the state JSON is the pointer
    for p in outdir.glob(f"{tag}.ckpt-e*"):      # keep only the newest
        if p.name != dest.name:
            shutil.rmtree(p, ignore_errors=True)
    return state["ckpt_write_sec"]


def load_checkpoint(outdir: Path, tag: str, signature: str):
    """(model, state) if a valid matching checkpoint exists, else (None, None)."""
    sp = _state_path(outdir, tag)
    if not sp.exists():
        return None, None
    try:
        st = json.loads(sp.read_text())
    except Exception as e:                        # truncated by a crash
        print(f"[{tag}] checkpoint state unreadable ({e}) — starting fresh", flush=True)
        return None, None
    if st.get("version") != CKPT_VERSION or st.get("signature") != signature:
        print(f"[{tag}] checkpoint signature mismatch — starting fresh", flush=True)
        return None, None
    mp = outdir / st.get("dir", "") / "model"
    if not mp.exists():
        return None, None
    from gensim.models import FastText
    try:
        model = FastText.load(str(mp))
    except Exception as e:
        print(f"[{tag}] checkpoint unloadable ({e}) — starting fresh", flush=True)
        return None, None
    return model, st


def clear_checkpoint(outdir: Path, tag: str) -> None:
    import shutil
    for p in outdir.glob(f"{tag}.ckpt-e*"):
        shutil.rmtree(p, ignore_errors=True)
    for p in (_state_path(outdir, tag), _state_path(outdir, tag).with_suffix(".json.tmp")):
        if p.exists():
            p.unlink()


# --- training ---------------------------------------------------------------
def _rel(p: Path) -> str:
    """Repo-relative path string when under the repo, else absolute (--out-root)."""
    return str(p.relative_to(REPO_ROOT)) if p.is_relative_to(REPO_ROOT) else str(p)



def train(args) -> dict:
    m = re.fullmatch(r"boot(\d+)", args.tag)
    if args.bootstrap_tokens and m and int(m.group(1)) >= boot_max():
        print(f"=== SKIP {args.cell}/{args.tag}: replicate index >= BOOT_MAX="
              f"{boot_max()} (queued, not trained)", flush=True)
        raise SystemExit(0)

    from gensim.models import FastText
    from gensim.models.word2vec import LineSentence

    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = REPO_ROOT / corpus
    if not corpus.exists():
        raise SystemExit(f"FATAL: corpus not found: {corpus}")

    root = Path(args.out_root) if args.out_root else ERA_DIR
    if not root.is_absolute():
        root = REPO_ROOT / root
    outdir = root / args.cell
    ensure_dir(outdir)
    meta: dict = {
        "cell": args.cell, "tag": args.tag, "corpus": str(corpus),
        "dim": args.dim, "sg": 1, "min_count": args.min_count,
        "max_final_vocab": args.max_final_vocab, "window": args.window,
        "negative": args.negative, "sample": args.sample, "epochs": args.epochs,
        "workers": args.workers, "seed": args.seed,
        "alpha": args.alpha, "min_alpha": args.min_alpha,
        "bootstrap_tokens": args.bootstrap_tokens,
        "min_n": args.min_n, "max_n": args.max_n, "bucket": args.bucket,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    signature = run_signature(args, corpus)
    ckpt_model, ckpt_state = (None, None) if args.no_resume else \
        load_checkpoint(outdir, args.tag, signature)

    tmp_corpus = None
    if args.bootstrap_tokens:
        tmp_corpus = root / "_tmp" / f"{args.cell}.{args.tag}.txt"
        want = ckpt_state.get("boot_bytes") if ckpt_state else None
        if tmp_corpus.exists() and want and tmp_corpus.stat().st_size == want:
            print(f"[{args.tag}] reusing bootstrap corpus {tmp_corpus}", flush=True)
            meta.update({k: ckpt_state[k] for k in
                         ("boot_lines", "boot_tokens_drawn", "corpus_lines", "corpus_tokens")
                         if k in ckpt_state})
        else:
            t0 = time.time()
            meta.update(write_bootstrap(corpus, tmp_corpus, args.bootstrap_tokens, args.seed))
            meta["boot_write_sec"] = round(time.time() - t0, 1)
            print(f"[{args.tag}] bootstrap corpus {meta['boot_tokens_drawn']:,} tokens "
                  f"in {meta['boot_write_sec']}s -> {tmp_corpus}", flush=True)
            # the draw is seed-deterministic; a resumed run must see the same one
            if ckpt_state and want and tmp_corpus.stat().st_size != want:
                raise SystemExit("ABORT: bootstrap draw differs from the checkpointed one")
        meta["boot_bytes"] = tmp_corpus.stat().st_size
        corpus = tmp_corpus

    sentences = LineSentence(str(corpus), max_sentence_length=10_000)
    epochs_done = 0
    if ckpt_model is not None:
        model = ckpt_model
        model.workers = args.workers
        epochs_done = int(ckpt_state["epochs_done"])
        meta.update({k: ckpt_state[k] for k in
                     ("vocab_build_sec", "vocab_size", "corpus_total_words") if k in ckpt_state})
        meta["resumed_from_epoch"] = epochs_done
        print(f"[{args.tag}] resumed from epoch {epochs_done} "
              f"(checkpoint {ckpt_state['dir']}, {ckpt_state.get('ckpt_utc')})", flush=True)
    else:
        model = FastText(vector_size=args.dim, sg=1, min_count=args.min_count,
                         window=args.window, negative=args.negative, sample=args.sample,
                         workers=args.workers, seed=args.seed, alpha=args.alpha,
                         min_alpha=args.min_alpha,
                         max_final_vocab=args.max_final_vocab,
                         min_n=args.min_n, max_n=args.max_n, bucket=args.bucket)
        t0 = time.time()
        model.build_vocab(corpus_iterable=sentences)
        meta["vocab_build_sec"] = round(time.time() - t0, 1)
        meta["vocab_size"] = len(model.wv)
        meta["corpus_total_words"] = int(model.corpus_total_words)
        print(f"[{args.tag}] vocab={meta['vocab_size']:,} corpus_words="
              f"{meta['corpus_total_words']:,} build={meta['vocab_build_sec']}s", flush=True)

    # rule 11(a): an empty vocab/corpus is FAILURE, never a fast clean run.
    if meta["vocab_size"] == 0 or meta["corpus_total_words"] == 0:
        raise SystemExit(f"ABORT: zero usable vocab/tokens from {corpus}")

    # Epoch-wise training: identical LR schedule to one train(epochs=E) call,
    # with an atomic checkpoint after every epoch (reboot/kill resume).
    state = {"signature": signature, "cell": args.cell, "tag": args.tag,
             "seed": args.seed, "epochs": args.epochs,
             "vocab_size": meta["vocab_size"],
             "vocab_build_sec": meta.get("vocab_build_sec"),
             "corpus_total_words": meta["corpus_total_words"],
             "train_sec_so_far": (ckpt_state or {}).get("train_sec_so_far", 0.0)}
    if args.bootstrap_tokens:
        state.update({k: meta[k] for k in
                      ("boot_bytes", "boot_lines", "boot_tokens_drawn",
                       "corpus_lines", "corpus_tokens") if k in meta})
    cum = float(state["train_sec_so_far"])
    ckpt_secs = []
    for e in range(epochs_done, args.epochs):
        sa, ea = alpha_window(e, args.epochs, args.alpha, args.min_alpha)
        t = time.time()
        model.train(corpus_iterable=sentences, total_examples=model.corpus_count,
                    total_words=model.corpus_total_words, epochs=1,
                    start_alpha=sa, end_alpha=ea)
        dt = time.time() - t
        cum += dt
        loss = model.get_latest_training_loss() if model.compute_loss else float("nan")
        print(f"[{args.tag}] epoch {e+1} done in {dt:7.1f}s (total {cum:7.1f}s) "
              f"loss={loss} alpha={sa:.6f}->{ea:.6f}", flush=True)
        state.update(epochs_done=e + 1, next_start_alpha=ea,
                     train_sec_so_far=round(cum, 1))
        cs = save_checkpoint(model, outdir, args.tag, state)
        ckpt_secs.append(cs)
        print(f"[{args.tag}] checkpoint epoch {e+1} written in {cs:.1f}s", flush=True)
    meta["train_sec"] = round(cum, 1)
    meta["epochs_this_process"] = args.epochs - epochs_done
    meta["ckpt_write_sec_mean"] = round(sum(ckpt_secs) / len(ckpt_secs), 1) if ckpt_secs else None
    meta["tokens_per_sec"] = round(meta["corpus_total_words"] * args.epochs
                                   / max(meta["train_sec"], 1e-9))

    # rule 11(c): key the health check on a static metric, not on literal nan.
    vecs = np.asarray([model.wv[w] for w in model.wv.index_to_key], dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1)
    meta["n_nonfinite_vectors"] = int((~np.isfinite(vecs)).any(axis=1).sum())
    meta["n_zero_vectors"] = int((norms < 1e-8).sum())
    meta["mean_vector_norm"] = float(norms.mean())
    if meta["n_nonfinite_vectors"] or meta["n_zero_vectors"] > 0.01 * len(norms) \
            or not np.isfinite(meta["mean_vector_norm"]) or meta["mean_vector_norm"] < 1e-6:
        raise SystemExit(f"ABORT: degenerate vectors — nonfinite="
                         f"{meta['n_nonfinite_vectors']} zero={meta['n_zero_vectors']} "
                         f"mean_norm={meta['mean_vector_norm']}")

    # Word vectors only (subword contributions already composed): ~0.4 GB/model
    # instead of ~3 GB with the ngram matrix, and all need.
    from gensim.models import KeyedVectors
    kv = KeyedVectors(vector_size=args.dim)
    kv.add_vectors(list(model.wv.index_to_key), vecs)
    for w in model.wv.index_to_key:
        kv.set_vecattr(w, "count", model.wv.get_vecattr(w, "count"))
    kv_path = outdir / f"{args.tag}.kv"
    kv.save(str(kv_path))
    meta["kv_path"] = _rel(kv_path)
    meta["kv_bytes"] = kv_path.stat().st_size

    if args.save_model:
        mp = outdir / f"{args.tag}.ft.model"
        model.save(str(mp))
        meta["ft_model_path"] = _rel(mp)

    clear_checkpoint(outdir, args.tag)   # final artefacts exist: drop the ~3 GB ckpt

    if tmp_corpus is not None and tmp_corpus.exists() and not args.keep_boot_corpus:
        os.remove(tmp_corpus)

    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (outdir / f"{args.tag}.meta.json").write_text(json.dumps(meta, indent=2))

    man = outdir / "manifest.json"
    rows = json.loads(man.read_text()) if man.exists() else []
    rows = [r for r in rows if r.get("tag") != args.tag] + [meta]
    man.write_text(json.dumps(rows, indent=2))

    print(json.dumps(meta, indent=2), flush=True)
    return meta


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--corpus", required=True)
    p.add_argument("--cell", required=True)
    p.add_argument("--tag", default="full")
    p.add_argument("--out-root", default=None,
                   help="models root (default models/era); uses models/hi -> models/hi/<cell>/")
    p.add_argument("--dim", type=int, default=300)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--min-count", type=int, default=5)
    p.add_argument("--max-final-vocab", type=int, default=300_000)
    p.add_argument("--window", type=int, default=5)
    p.add_argument("--negative", type=int, default=5)
    p.add_argument("--sample", type=float, default=1e-4)
    p.add_argument("--min-n", type=int, default=3)
    p.add_argument("--max-n", type=int, default=6)
    p.add_argument("--bucket", type=int, default=2_000_000)
    p.add_argument("--workers", type=int, default=28)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--alpha", type=float, default=0.025)
    p.add_argument("--min-alpha", type=float, default=0.0001)
    p.add_argument("--no-resume", action="store_true",
                   help="ignore any existing checkpoint and train from scratch")
    p.add_argument("--bootstrap-tokens", type=int, default=0)
    p.add_argument("--keep-boot-corpus", action="store_true")
    p.add_argument("--save-model", action="store_true",
                   help="also save the full FastText model (subword OOV lookup)")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
