"""GPU (PyTorch) fastText-style skip-gram-with-negative-sampling trainer.

A drop-in *alternative* to `src/train_embed.py` (gensim, CPU) for the era-cell
models: same hyperparameter defaults (dim 300, sg, window 5, negative 5,
sample 1e-4, min_count 5, max_final_vocab 300k, char n-grams 3-6, bucket 2M)
and the same output contract — a gensim `KeyedVectors` `.kv` of the in-vocab,
subword-composed word vectors, plus `<tag>.meta.json`.

Why: the CPU route costs 10-19 process-days for a full bootstrap design.
This trainer pre-tokenises the corpus once to an int32 memmap, then does
subsampling, pair generation, negative sampling and the SGD updates entirely
on the GPU in large batches of centre words.

Three stages (each resumable; `train` writes a checkpoint every epoch):

    prepare   corpus.txt        -> <prep>/tokens.i32 + vocab.tsv + meta.json
    train     <prep>            -> <out>/<tag>.{vecs.npy,ngrams.npy,...}
    to-kv     <out>/<tag>.*     -> <out>/<tag>.kv   (needs gensim, not torch)

`train` runs `to-kv` automatically in a subprocess under the NLP interpreter
(gensim) when torch and gensim live in different envs, which is the case on
this box: torch is not installed in `NLP`, so `prepare`/`train` run under a
torch env and only the `.kv` write needs gensim.

Examples
--------
    # 1) one-off tokenisation (CPU, single core)
    python -u src/train_embed_gpu.py prepare --corpus data/clean/en1600.txt \
        --prep models/gpu_pilot/prep/en1600
    # 2) GPU training
    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 \
    python -u src/train_embed_gpu.py train --prep models/gpu_pilot/prep/en1600 \
        --out models/gpu_pilot/en1600 --tag gpu --epochs 10
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT, ensure_dir  # noqa: E402

SENTINEL = -1          # segment break in the token stream (line / 10k-token cut)
MAX_SENT = 10_000      # mirrors gensim LineSentence(max_sentence_length=10000)


# --------------------------------------------------------------------------
# fastText subword hashing (bit-compatible with gensim's ft_hash_bytes)
# --------------------------------------------------------------------------
def ft_hash_bytes(b: bytes) -> int:
    """FNV-1a as fastText/gensim compute it: bytes are treated as *signed* char."""
    h = 2166136261
    for c in b:
        h ^= (c - 256 if c > 127 else c) & 0xFFFFFFFF
        h = (h * 16777619) & 0xFFFFFFFF
    return h


def compute_ngrams(word: str, min_n: int, max_n: int) -> list[str]:
    text = "<" + word + ">"
    out = []
    for n in range(min_n, max_n + 1):
        if n > len(text):
            break
        for i in range(len(text) - n + 1):
            out.append(text[i:i + n])
    return out


def ngram_hashes(word: str, min_n: int, max_n: int, bucket: int) -> list[int]:
    return [ft_hash_bytes(g.encode("utf-8")) % bucket
            for g in compute_ngrams(word, min_n, max_n)]


def oov_vector(word: str, vectors_vocab: np.ndarray, vectors_ngrams: np.ndarray,
               index: dict[str, int], min_n: int = 3, max_n: int = 6,
               bucket: int = 2_000_000) -> np.ndarray:
    """fastText subword composition for any word, in- or out-of-vocabulary.

    Mirrors what `train` does for the saved `.kv`: mean of the word row (when
    known) and its character-n-gram rows. Load the two matrices from
    `<tag>.vectors_vocab.npy` / `<tag>.vectors_ngrams.npy`.
    """
    rows = [vectors_ngrams[h] for h in ngram_hashes(word, min_n, max_n, bucket)]
    if word in index:
        rows.append(vectors_vocab[index[word]])
    if not rows:
        raise KeyError(word)
    return np.mean(rows, axis=0)


def build_bags(words: list[str], min_n: int, max_n: int, bucket: int
               ) -> tuple[np.ndarray, np.ndarray]:
    """Per-word input 'bag': [word_row] + [V + ngram_row ...] -> (flat, offsets).

    Row space is the single matrix [0..V) words, [V..V+bucket) n-grams, so one
    `embedding_bag` gather and one `index_add_` scatter cover both.
    """
    V = len(words)
    flat: list[int] = []
    off = np.zeros(V + 1, dtype=np.int64)
    for i, w in enumerate(words):
        flat.append(i)
        flat.extend(V + h for h in ngram_hashes(w, min_n, max_n, bucket))
        off[i + 1] = len(flat)
    return np.asarray(flat, dtype=np.int64), off


# --------------------------------------------------------------------------
# stage 1: prepare
# --------------------------------------------------------------------------
def iter_lines(path: Path, chunk_bytes: int = 1 << 24):
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            yield line


def build_vocab(corpus: Path, min_count: int, max_final_vocab: int,
                max_tokens: int, vocab_tsv: Path | None) -> tuple[list[str], np.ndarray, dict]:
    from collections import Counter
    info: dict = {}
    t0 = time.time()
    if vocab_tsv is not None and vocab_tsv.exists() and not max_tokens:
        pairs = []
        with open(vocab_tsv, "r", encoding="utf-8") as fh:
            for ln in fh:
                w, _, c = ln.rstrip("\n").partition("\t")
                if c:
                    pairs.append((w, int(c)))
        info["vocab_source"] = str(vocab_tsv)
    else:
        cnt: Counter = Counter()
        n = 0
        for line in iter_lines(corpus):
            toks = line.split()
            cnt.update(toks)
            n += len(toks)
            if max_tokens and n >= max_tokens:
                break
        pairs = list(cnt.items())
        info["vocab_source"] = "counted"
    pairs.sort(key=lambda kv: (-kv[1], kv[0]))
    # gensim Word2Vec.prepare_vocab rule: when the cap binds, drop the WHOLE tie
    # class at the cap (calc_min_count = count of the (cap+1)-th type + 1), so the
    # vocab can be < max_final_vocab — identical to the gensim arm's vocabularies.
    eff_min = min_count
    if max_final_vocab and max_final_vocab < len(pairs):
        eff_min = max(min_count, pairs[max_final_vocab][1] + 1)
    kept = [(w, c) for w, c in pairs if c >= eff_min]
    info.update(vocab_sec=round(time.time() - t0, 1),
                effective_min_count=int(eff_min),
                n_types_total=len(pairs))
    return [w for w, _ in kept], np.asarray([c for _, c in kept], dtype=np.int64), info


def prepare(args) -> dict:
    corpus = Path(args.corpus)
    if not corpus.is_absolute():
        corpus = REPO_ROOT / corpus
    if not corpus.exists():
        raise SystemExit(f"FATAL: corpus not found: {corpus}")
    prep = ensure_dir(Path(args.prep) if Path(args.prep).is_absolute() else REPO_ROOT / args.prep)

    vt = corpus.with_suffix("").with_suffix(".vocab.tsv")
    words, counts, info = build_vocab(corpus, args.min_count, args.max_final_vocab,
                                      args.max_tokens, None if args.no_vocab_tsv else vt)
    if not words:
        raise SystemExit("ABORT: empty vocabulary")
    index = {w: i for i, w in enumerate(words)}
    print(f"[prepare] vocab={len(words):,} eff_min_count={info['effective_min_count']} "
          f"({info['vocab_sec']}s, source={info['vocab_source']})", flush=True)

    with open(prep / "vocab.tsv", "w", encoding="utf-8") as fh:
        for w, c in zip(words, counts):
            fh.write(f"{w}\t{int(c)}\n")

    t0 = time.time()
    tok_path = prep / "tokens.i32"
    n_raw = n_kept = n_seg = 0
    buf_cap = 1 << 22
    buf = np.empty(buf_cap + MAX_SENT + 8, dtype=np.int32)
    k = 0
    with open(tok_path, "wb") as out:
        for line in iter_lines(corpus):
            toks = line.split()
            n_raw += len(toks)
            pos = 0
            while pos < len(toks):
                piece = toks[pos:pos + MAX_SENT]
                pos += MAX_SENT
                for w in piece:
                    i = index.get(w)
                    if i is not None:
                        buf[k] = i
                        k += 1
                buf[k] = SENTINEL
                k += 1
                n_seg += 1
                if k >= buf_cap:
                    out.write(buf[:k].tobytes())
                    n_kept += k
                    k = 0
            if args.max_tokens and n_raw >= args.max_tokens:
                break
        if k:
            out.write(buf[:k].tobytes())
            n_kept += k
    n_kept -= n_seg  # sentinels are not tokens
    meta = {
        "corpus": str(corpus), "prep": str(prep),
        "n_tokens_raw": n_raw, "n_tokens_invocab": n_kept, "n_segments": n_seg,
        "vocab_size": len(words), "min_count": args.min_count,
        "max_final_vocab": args.max_final_vocab,
        "tokenise_sec": round(time.time() - t0, 1),
        "stream_len": n_kept + n_seg,
        **info,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    if n_kept == 0:
        raise SystemExit("ABORT: zero in-vocab tokens written")
    (prep / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[prepare] {n_kept:,} in-vocab tokens of {n_raw:,} raw "
          f"in {meta['tokenise_sec']}s -> {tok_path}", flush=True)
    return meta


# --------------------------------------------------------------------------
# stage 2: train (GPU)
# --------------------------------------------------------------------------
def train(args) -> dict:
    import torch
    import torch.nn.functional as F

    torch.set_num_threads(min(4, args.cpu_threads))
    prep = Path(args.prep) if Path(args.prep).is_absolute() else REPO_ROOT / args.prep
    pmeta = json.loads((prep / "meta.json").read_text())
    out_dir = ensure_dir(Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out)
    tag = args.tag

    words, counts = [], []
    with open(prep / "vocab.tsv", "r", encoding="utf-8") as fh:
        for ln in fh:
            w, _, c = ln.rstrip("\n").partition("\t")
            words.append(w)
            counts.append(int(c))
    V, D = len(words), args.dim
    counts = np.asarray(counts, dtype=np.float64)

    dev = torch.device("cuda")
    name = torch.cuda.get_device_name(0)
    print(f"[{tag}] device={name} V={V:,} dim={D} bucket={args.bucket:,}", flush=True)

    t_bag = time.time()
    bag_cache = prep / f"bags_{args.min_n}_{args.max_n}_{args.bucket}.npz"
    if bag_cache.exists():
        z = np.load(bag_cache)
        flat, boff = z["flat"], z["off"]
    else:
        flat, boff = build_bags(words, args.min_n, args.max_n, args.bucket)
        np.savez(bag_cache, flat=flat, off=boff)
    bag_flat = torch.from_numpy(flat).to(dev)
    bag_off = torch.from_numpy(boff).to(dev)
    bag_len = (bag_off[1:] - bag_off[:-1]).to(torch.int64)
    print(f"[{tag}] bags: {flat.size:,} rows, mean {flat.size / V:.1f}/word "
          f"({time.time() - t_bag:.1f}s)", flush=True)

    # --- tables -----------------------------------------------------------
    total = counts.sum()
    thr = args.sample * total
    keep = (np.sqrt(counts / thr) + 1.0) * (thr / counts)
    keep_p = torch.from_numpy(np.clip(keep, 0.0, 1.0).astype(np.float32)).to(dev)
    pw = counts ** args.ns_exponent
    cum = torch.from_numpy((np.cumsum(pw) / pw.sum()).astype(np.float32)).to(dev)

    g = torch.Generator(device=dev)
    g.manual_seed(args.seed)
    emb = (torch.rand(V + args.bucket, D, device=dev, generator=g) - 0.5) / D
    syn1 = torch.zeros(V, D, device=dev)
    adagrad = args.optimizer == "adagrad"
    if adagrad:
        h_emb = torch.zeros_like(emb)
        h_out = torch.zeros_like(syn1)

    def apply_upd(W_, H_, idx, vals, lr):
        """Row-wise update. Batched SGD explodes on frequent rows (thousands of
        collisions in one batch, no within-batch saturation feedback), so the
        default is row-wise Adagrad: per-row step is bounded by lr regardless of
        how many pairs hit that row."""
        if not adagrad:
            W_.index_add_(0, idx, vals * (-lr))
            return
        u, inv = torch.unique(idx, return_inverse=True)
        gu = torch.zeros(u.numel(), D, device=vals.device, dtype=vals.dtype)
        gu.index_add_(0, inv, vals)
        hu = H_[u] + gu * gu
        H_[u] = hu
        W_[u] = W_[u] - lr * gu / (hu.sqrt() + 1e-10)

    stream = np.memmap(prep / "tokens.i32", dtype=np.int32, mode="r")
    S = stream.shape[0]
    n_tok = pmeta["n_tokens_invocab"]
    total_target = n_tok * args.epochs

    meta = {
        "tag": tag, "prep": str(prep), "corpus": pmeta["corpus"], "device": name,
        "dim": D, "sg": 1, "window": args.window, "negative": args.negative,
        "sample": args.sample, "epochs": args.epochs, "seed": args.seed,
        "min_n": args.min_n, "max_n": args.max_n, "bucket": args.bucket,
        "batch_centers": args.batch_centers, "chunk_tokens": args.chunk_tokens,
        "lr": args.lr, "min_lr": args.min_lr, "optimizer": args.optimizer,
        "trainer": "train_embed_gpu.py",
        "vocab_size": V, "corpus_total_words": int(pmeta["n_tokens_raw"]),
        "n_tokens_invocab": int(n_tok),
        "min_count": pmeta.get("effective_min_count", args.min_count),
        "max_final_vocab": pmeta.get("max_final_vocab"),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "epoch_log": [],
    }
    prog_path = out_dir / f"{tag}.progress.json"
    W = args.window
    offs = torch.tensor([o for o in range(-W, W + 1) if o != 0], device=dev)
    absoff = offs.abs()
    done = 0
    t_start = time.time()
    n_pairs_total = 0
    ep0 = 1
    ck = out_dir / f"{tag}.ckpt.npz"
    if args.resume and ck.exists():
        z = np.load(ck)
        emb.copy_(torch.from_numpy(z["emb"]).to(dev))
        syn1.copy_(torch.from_numpy(z["syn1"]).to(dev))
        if adagrad and "h_emb" in z:
            h_emb.copy_(torch.from_numpy(z["h_emb"]).to(dev))
            h_out.copy_(torch.from_numpy(z["h_out"]).to(dev))
        ep0 = int(z["epoch"]) + 1
        done = int(z["done"])
        if prog_path.exists():
            meta["epoch_log"] = json.loads(prog_path.read_text()).get("epoch_log", [])
        print(f"[{tag}] resumed from {ck} at epoch {ep0} (done={done:,} tokens)", flush=True)

    for ep in range(ep0, args.epochs + 1):
        t_ep = time.time()
        ep_pairs = 0
        ep_loss = 0.0
        ep_batches = 0
        for a in range(0, S, args.chunk_tokens):
            chunk = torch.from_numpy(np.array(stream[a:a + args.chunk_tokens])).to(dev)
            seg = torch.cumsum((chunk < 0).to(torch.int32), 0)
            ok = chunk >= 0
            ids = torch.where(ok, chunk, torch.zeros_like(chunk)).to(torch.int64)
            r = torch.rand(chunk.shape[0], device=dev, generator=g)
            sel = (ok & (r < keep_p[ids])).nonzero(as_tuple=True)[0]
            t = ids[sel]
            s = seg[sel]
            N = t.numel()
            if N == 0:
                continue
            b_i = torch.randint(1, W + 1, (N,), device=dev, generator=g)
            done += int((chunk >= 0).sum().item())
            for i in range(0, N, args.batch_centers):
                j = min(i + args.batch_centers, N)
                B = j - i
                rows = torch.arange(i, j, device=dev)
                cpos = rows[:, None] + offs[None, :]
                inrange = (cpos >= 0) & (cpos < N)
                cp = cpos.clamp(0, N - 1)
                valid = inrange & (absoff[None, :] <= b_i[rows][:, None]) \
                    & (s[cp] == s[rows][:, None])
                pc, col = valid.nonzero(as_tuple=True)
                if pc.numel() == 0:
                    continue
                ctx = t[cp[pc, col]]
                P = pc.numel()
                ep_pairs += P

                lr = max(args.min_lr, args.lr * (1.0 - done / max(total_target, 1)))
                c = t[rows]
                # --- forward: input = mean(word vec + its n-gram vecs) -----
                ln = bag_len[c]
                cum_off = torch.cumsum(ln, 0) - ln
                rep = torch.repeat_interleave(torch.arange(B, device=dev), ln)
                within = torch.arange(int(ln.sum().item()), device=dev) - cum_off[rep]
                fl = bag_flat[bag_off[c][rep] + within]
                vin = F.embedding_bag(fl, emb, offsets=cum_off, mode="sum") / ln[:, None].float()
                v = vin[pc]
                neg = torch.searchsorted(
                    cum, torch.rand(P, args.negative, device=dev, generator=g).contiguous())
                neg = neg.clamp(0, V - 1)
                o_pos = syn1[ctx]
                o_neg = syn1[neg]
                sp = (v * o_pos).sum(-1)
                sn = torch.einsum("pd,pkd->pk", v, o_neg)
                gp = torch.sigmoid(sp) - 1.0
                gn = torch.sigmoid(sn)
                if args.log_loss and ep_batches % args.log_every == 0:
                    ep_loss += float(-(F.logsigmoid(sp).mean()
                                       + F.logsigmoid(-sn).sum(-1).mean()))
                # --- backward (plain SGD, word2vec-style linear LR decay) --
                gv = gp[:, None] * o_pos + torch.einsum("pk,pkd->pd", gn, o_neg)
                apply_upd(syn1, h_out if adagrad else None,
                          torch.cat([ctx, neg.reshape(-1)]),
                          torch.cat([gp[:, None] * v,
                                     (gn[:, :, None] * v[:, None, :]).reshape(-1, D)]), lr)
                gbag = torch.zeros(B, D, device=dev).index_add_(0, pc, gv)
                gbag = gbag / ln[:, None].float()
                apply_upd(emb, h_emb if adagrad else None, fl, gbag[rep], lr)
                ep_batches += 1
        torch.cuda.synchronize()
        dt = time.time() - t_ep
        n_pairs_total += ep_pairs
        row = {"epoch": ep, "sec": round(dt, 1), "pairs": int(ep_pairs),
               "tokens_raw_per_sec": round(pmeta["n_tokens_raw"] / max(dt, 1e-9)),
               "pairs_per_sec": round(ep_pairs / max(dt, 1e-9)),
               "lr_end": round(lr, 6),
               "mean_loss_sampled": round(ep_loss / max(ep_batches // args.log_every, 1), 4)
               if args.log_loss else None,
               "vram_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        meta["epoch_log"].append(row)
        print(f"[{tag}] epoch {ep}/{args.epochs} {dt:7.1f}s "
              f"raw_tok/s={row['tokens_raw_per_sec']:,} pairs/s={row['pairs_per_sec']:,} "
              f"lr={row['lr_end']:.5f} loss={row['mean_loss_sampled']} "
              f"vram={row['vram_gb']}GB", flush=True)
        prog_path.write_text(json.dumps(meta, indent=2))
        if args.checkpoint_every and ep % args.checkpoint_every == 0 and ep < args.epochs:
            t_ck = time.time()
            tmp = out_dir / f"{tag}.ckpt.tmp.npz"
            arrs = {"emb": emb.cpu().numpy(), "syn1": syn1.cpu().numpy(),
                    "epoch": np.int64(ep), "done": np.int64(done)}
            if adagrad:
                arrs["h_emb"] = h_emb.cpu().numpy()
                arrs["h_out"] = h_out.cpu().numpy()
            np.savez(tmp, **arrs)
            tmp.replace(ck)   # atomic: a reboot mid-write cannot corrupt the ckpt
            print(f"[{tag}] checkpoint after epoch {ep} ({time.time() - t_ck:.0f}s)",
                  flush=True)
        if ep_pairs == 0:  # rule 11(a): a dead epoch is FAILURE, not a fast run
            raise SystemExit(f"ABORT: epoch {ep} produced zero training pairs")
        if args.stop_file and Path(args.stop_file).exists() and ep < args.epochs:
            # clean hand-back of the card: the epoch checkpoint above has landed
            print(f"[{tag}] STOP requested ({args.stop_file}) after epoch {ep}; "
                  f"resume with --resume", flush=True)
            sys.exit(3)

    meta["train_sec"] = round(time.time() - t_start, 1)
    meta["tokens_per_sec"] = round(pmeta["n_tokens_raw"] * args.epochs
                                   / max(meta["train_sec"], 1e-9))
    meta["pairs_total"] = int(n_pairs_total)
    meta["peak_vram_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)

    # word vectors = subword-composed, exactly what gensim's wv gives for in-vocab
    with torch.no_grad():
        wv = torch.empty(V, D, device=dev)
        step = 65536
        allc = torch.arange(V, device=dev)
        for i in range(0, V, step):
            c = allc[i:i + step]
            ln = bag_len[c]
            cum_off = torch.cumsum(ln, 0) - ln
            rep = torch.repeat_interleave(torch.arange(c.numel(), device=dev), ln)
            within = torch.arange(int(ln.sum().item()), device=dev) - cum_off[rep]
            fl = bag_flat[bag_off[c][rep] + within]
            wv[i:i + c.numel()] = F.embedding_bag(fl, emb, offsets=cum_off,
                                                  mode="sum") / ln[:, None].float()
    vecs = wv.cpu().numpy()
    norms = np.linalg.norm(vecs, axis=1)
    meta["n_nonfinite_vectors"] = int((~np.isfinite(vecs)).any(axis=1).sum())
    meta["n_zero_vectors"] = int((norms < 1e-8).sum())
    meta["mean_vector_norm"] = float(norms.mean())
    if meta["n_nonfinite_vectors"] or meta["n_zero_vectors"] > 0.01 * V \
            or not np.isfinite(meta["mean_vector_norm"]) or meta["mean_vector_norm"] < 1e-6:
        raise SystemExit(f"ABORT: degenerate vectors — nonfinite="
                         f"{meta['n_nonfinite_vectors']} zero={meta['n_zero_vectors']} "
                         f"mean_norm={meta['mean_vector_norm']}")

    np.save(out_dir / f"{tag}.vecs.npy", vecs)
    np.save(out_dir / f"{tag}.vectors_vocab.npy", emb[:V].cpu().numpy())
    if args.save_ngrams:
        np.save(out_dir / f"{tag}.vectors_ngrams.npy", emb[V:].cpu().numpy())
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (out_dir / f"{tag}.meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps({k: v for k, v in meta.items() if k != "epoch_log"}, indent=2), flush=True)

    if not args.no_kv:
        to_kv_maybe_subprocess(out_dir, tag, prep)
    return meta


# --------------------------------------------------------------------------
# stage 3: to-kv (gensim; no torch needed)
# --------------------------------------------------------------------------
def to_kv(args) -> Path:
    from gensim.models import KeyedVectors
    out_dir = Path(args.out) if Path(args.out).is_absolute() else REPO_ROOT / args.out
    prep = Path(args.prep) if Path(args.prep).is_absolute() else REPO_ROOT / args.prep
    vecs = np.load(out_dir / f"{args.tag}.vecs.npy")
    words, counts = [], []
    with open(prep / "vocab.tsv", "r", encoding="utf-8") as fh:
        for ln in fh:
            w, _, c = ln.rstrip("\n").partition("\t")
            words.append(w)
            counts.append(int(c))
    kv = KeyedVectors(vector_size=vecs.shape[1])
    kv.add_vectors(words, vecs.astype(np.float32))
    for w, c in zip(words, counts):
        kv.set_vecattr(w, "count", c)
    p = out_dir / f"{args.tag}.kv"
    kv.save(str(p))
    print(f"[to-kv] {len(words):,} vectors -> {p}", flush=True)
    return p


def to_kv_maybe_subprocess(out_dir: Path, tag: str, prep: Path) -> None:
    ns = argparse.Namespace(out=str(out_dir), tag=tag, prep=str(prep))
    try:
        to_kv(ns)
        return
    except ImportError:
        pass
    py = os.environ.get("NLP_PYTHON")
    if not py:
        raise SystemExit("FATAL: NLP_PYTHON is unset (no default account path); set it to the NLP env python")
    if not os.access(py, os.X_OK):
        print(f"WARN: no gensim here and no NLP python at {py}; run `to-kv` manually",
              file=sys.stderr, flush=True)
        return
    subprocess.run([py, "-u", str(Path(__file__).resolve()), "to-kv",
                    "--out", str(out_dir), "--tag", tag, "--prep", str(prep)], check=True)


# --------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    q = sub.add_parser("prepare")
    q.add_argument("--corpus", required=True)
    q.add_argument("--prep", required=True)
    q.add_argument("--min-count", type=int, default=5)
    q.add_argument("--max-final-vocab", type=int, default=300_000)
    q.add_argument("--max-tokens", type=int, default=0, help="truncate corpus (pilots)")
    q.add_argument("--no-vocab-tsv", action="store_true",
                   help="always count the corpus instead of reusing <corpus>.vocab.tsv")
    q.set_defaults(func=prepare)

    t = sub.add_parser("train")
    t.add_argument("--prep", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--tag", default="gpu")
    t.add_argument("--dim", type=int, default=300)
    t.add_argument("--epochs", type=int, default=10)
    t.add_argument("--window", type=int, default=5)
    t.add_argument("--negative", type=int, default=5)
    t.add_argument("--sample", type=float, default=1e-4)
    t.add_argument("--ns-exponent", type=float, default=0.75)
    t.add_argument("--min-count", type=int, default=5)
    t.add_argument("--min-n", type=int, default=3)
    t.add_argument("--max-n", type=int, default=6)
    t.add_argument("--bucket", type=int, default=2_000_000)
    t.add_argument("--optimizer", choices=("adagrad", "sgd"), default="adagrad")
    t.add_argument("--lr", type=float, default=0.05,
                   help="0.05 suits row-wise Adagrad; word2vec-style sgd wants ~0.025 "
                        "AND a small --batch-centers (it diverges on big batches)")
    t.add_argument("--min-lr", type=float, default=1e-4)
    t.add_argument("--batch-centers", type=int, default=65_536)
    t.add_argument("--chunk-tokens", type=int, default=8_000_000)
    t.add_argument("--seed", type=int, default=1)
    t.add_argument("--cpu-threads", type=int, default=4)
    t.add_argument("--checkpoint-every", type=int, default=1)
    t.add_argument("--resume", action="store_true",
                   help="continue from <out>/<tag>.ckpt.npz if present (reboot recovery)")
    t.add_argument("--stop-file", default=None,
                   help="if this path exists after an epoch checkpoint, exit 3 (clean stop)")
    t.add_argument("--save-ngrams", action="store_true",
                   help="also save the 2M-row n-gram matrix (OOV lookup)")
    t.add_argument("--log-loss", action="store_true", default=True)
    t.add_argument("--no-log-loss", dest="log_loss", action="store_false")
    t.add_argument("--log-every", type=int, default=50)
    t.add_argument("--no-kv", action="store_true")
    t.set_defaults(func=train)

    k = sub.add_parser("to-kv")
    k.add_argument("--out", required=True)
    k.add_argument("--tag", default="gpu")
    k.add_argument("--prep", required=True)
    k.set_defaults(func=to_kv)
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.func(a)
