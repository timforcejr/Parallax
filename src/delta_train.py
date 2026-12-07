"""Variant B: translate-and-delta-train (PLAN §2, §5 Phase 3), plus the
budget-matched A comparator, with per-epoch checkpoint + BLI.

One invocation = one (arm, seed) run of gensim Word2Vec skip-gram on an ES corpus
(default: a 300M-token line bootstrap of data/clean/eswiki.txt; the draw depends on
--boot-seed only, so every arm of one seed sees the same draw and the same vocab).

Arms:
  B0    every ES word with a single EN translation in MUSE 0-5000 (--one-to-one
        es-unique, 2,519 words) starts at the ENmod vector of its translation, times one
        global scalar so the init mean norm = --init-scale-norm (1.2; 0 = raw, the
        labelled non-gating B0-raw ablation); the rest random; no anchoring.
  B1i   B0 init; --anchors words frozen (per-word gensim vectors_lockf = 0).
  B1ii  B0 init; --anchors words pulled toward their init after every epoch:
        v <- (1 - beta) v + beta v0. LABEL: an epoch-level proximal approximation of an
        L2 penalty (beta = eta*lambda / (1 + eta*lambda)), not a per-update penalty.
  Ball  B0 init; every initialised dictionary word frozen.
  A     random init (no EN copy); scored after Procrustes to ENmod on MUSE 0-5000.
Pull-back (B1ii) and freezing target the scaled init. B1 anchor lists are labelled by
count (anchor_count_label): < --min-anchors (500) aborts, < 2,000 'under PLAN's
few-thousand', 2,000-5,000 in-target.
B spaces are scored with the identity map in the ENmod frame (primary); a Procrustes
refit on 0-5000 is logged beside it as a diagnostic (`p1_csls_refit`).

Outputs (format_version variantB-v1; new names only, nothing existing is touched):
  <out-root>/<arm>_s<seed>/init.npz        init words, their EN source words, init vectors
  <out-root>/<arm>_s<seed>/e<k>.kv         per-epoch slim KeyedVectors (top --slim-top
                                           + every dictionary word; vecattr rank, count)
  <out-root>/<arm>_s<seed>/final.kv        full final KeyedVectors (count vecattr)
  <out-root>/<arm>_s<seed>/meta.json       config, timings, health readings
  <eval-dir>/bli_<arm>_s<seed>.csv         one row per epoch (0 = init) + .provenance.json
  `merge` -> outputs/eval/variantB_bli_epochs.csv (arm x seed x epoch) + sidecar.
Kill/reboot safe: a full Word2Vec checkpoint after every epoch (latest kept), resumed
when the run signature matches; removed once final.kv exists.

    python -u src/delta_train.py train --arm B0 --seed 1 --workers 8
    python -u src/delta_train.py train --arm B0 --seed 1 --init-scale-norm 0 --tag B0raw_s1
    python -u src/delta_train.py train --arm B1i --seed 1 --anchors models/variantB/anchors/anchors_movement.txt \\
        --min-anchors 0 --variant-label B1i-459 --tag B1i459_s1   # non-gating
    python -u src/delta_train.py merge
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_CLEAN, DATA_RAW, MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402
import provstamp  # noqa: E402 

provstamp.register(__file__)

FORMAT_VERSION = "variantB-v1"
CKPT_VERSION = 1
ARMS = ("B0", "B1i", "B1ii", "Ball", "A")
B_ARMS = ("B0", "B1i", "B1ii", "Ball")
VB_DIR = MODELS / "variantB"
EVAL_DIR = OUTPUTS_EVAL / "variantB"
MERGED_CSV = OUTPUTS_EVAL / "variantB_bli_epochs.csv"
MUSE_TRAIN = DATA_RAW / "muse" / "es-en.0-5000.txt"
MUSE_TEST = DATA_RAW / "muse" / "es-en.5000-6500.txt"
EN_KV = MODELS / "era" / "enmod" / "full.kv"
ES_CORPUS = DATA_CLEAN / "eswiki.txt"
INIT_SCALE_NORM = 1.2          # Coder smoke Word2Vec mean norm, not a BLI value
ANCHOR_TARGET = (500, 5_000)
ANCHOR_PLAN_MIN = 2_000        # PLAN's "few thousand"


# ---------------------------------------------------------------- helpers
def _abs(p) -> Path:
    p = Path(p)
    return p if p.is_absolute() else REPO_ROOT / p


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for blk in iter(lambda: fh.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def sha256_words(words) -> str:
    return hashlib.sha256("\n".join(sorted(words)).encode()).hexdigest()


def load_dicts(train_path: Path, test_path: Path):
    """MUSE es-en files are '<es> <en>' per line (order src-en)."""
    from align import load_seed_dict
    tr, _ = load_seed_dict(train_path, order="src-en")
    te, _ = load_seed_dict(test_path, order="src-en")
    return tr, te


def one_to_one(pairs, mode: str = "strict") -> dict[str, str]:
    """es -> en for dictionary entries counted as one-to-one.
    strict    : the ES word has exactly one EN translation AND that EN word has exactly
                one ES source (MUSE es-en 0-5000: 1,418 of 5,000 ES words).
    es-unique : the ES word has exactly one EN translation (2,519 of 5,000)."""
    if mode not in ("strict", "es-unique"):
        raise ValueError(f"unknown one-to-one mode {mode!r}")
    n_es, n_en = {}, {}
    for a, b in pairs:
        n_es[a] = n_es.get(a, 0) + 1
        n_en[b] = n_en.get(b, 0) + 1
    return {a: b for a, b in pairs
            if n_es[a] == 1 and (mode == "es-unique" or n_en[b] == 1)}


def assert_disjoint(words, test_words, what: str) -> None:
    bad = set(words) & set(test_words)
    if bad:
        raise SystemExit(f"ABORT: {len(bad)} {what} are held-out test words "
                         f"(e.g. {sorted(bad)[:5]}); anchors ∩ test must be ∅")


def init_map(es_vocab, en_vocab, train_pairs, test_pairs,
             mode: str = "es-unique") -> tuple[dict, dict]:
    """One-to-one 0-5000 entries in both vocabularies, never a held-out test word."""
    test_src = {a for a, _ in test_pairs}
    o2o = one_to_one(train_pairs, mode)
    m = {a: b for a, b in o2o.items()
         if a in es_vocab and b in en_vocab and a not in test_src}
    stats = dict(n_train_pairs=len(train_pairs), n_one_to_one=len(o2o),
                 n_init=len(m), n_dropped_test_overlap=sum(a in test_src for a in o2o), one_to_one_mode=mode)
    assert_disjoint(m, test_src, "init words")
    return m, stats


def anchor_count_label(n: int, target=ANCHOR_TARGET, plan_min: int = ANCHOR_PLAN_MIN) -> dict:
    """anchor target 500-5,000; below 2,000 labelled; below 500 = no B1 launch."""
    lo, hi = target
    if n < lo:
        label = f"below-floor (<{lo}): no B1 launch"
    elif n > hi:
        label = f"above-target (>{hi})"
    elif n < plan_min:
        label = "under PLAN's few-thousand"
    else:
        label = "in-target"
    return dict(n_anchors=int(n), in_target=bool(lo <= n <= hi), label=label,
                target=[lo, hi], plan_min=plan_min)


def scale_init(src: np.ndarray, target_norm: float) -> tuple[np.ndarray, dict]:
    """multiply every init vector by ONE global scalar so their mean L2 norm is
    target_norm (cosines between init vectors unchanged). target_norm 0/None = raw."""
    pre = float(np.linalg.norm(src, axis=1).mean()) if len(src) else float("nan")
    if not target_norm:
        return src, dict(target_mean_norm=None, factor=1.0, pre_mean_norm=pre,
                         post_mean_norm=pre, scaled=False)
    if not (np.isfinite(pre) and pre > 0):
        raise SystemExit(f"ABORT: init mean norm {pre} cannot be scaled")
    f = float(target_norm) / pre
    out = (src * np.float32(f)).astype(np.float32)
    return out, dict(target_mean_norm=float(target_norm), factor=f, pre_mean_norm=pre,
                     post_mean_norm=float(np.linalg.norm(out, axis=1).mean()), scaled=True)


def read_anchor_file(path: Path) -> list[str]:
    """First column of a text file ('#' comments, blank lines ignored)."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            out.append(line.split()[0])
    return list(dict.fromkeys(out))


def set_lockf(model, frozen_idx) -> int:
    """Per-word lock factors: 0.0 freezes a word's input vector (syn0), 1.0 trains it.
    gensim reads vectors_lockf[i % len], so a full-length array makes it per-word."""
    from gensim.models.word2vec import REAL
    lock = np.ones(len(model.wv), dtype=REAL)
    lock[np.asarray(list(frozen_idx), dtype=np.int64)] = 0.0
    model.wv.vectors_lockf = lock
    return int((lock == 0).sum())


def pull_back(vectors: np.ndarray, idx: np.ndarray, init_vecs: np.ndarray, beta: float) -> None:
    """In place: v <- (1 - beta) v + beta v0 for rows idx."""
    vectors[idx] = (1.0 - beta) * vectors[idx] + beta * init_vecs


def score_epoch(wv, en_kv, arm: str, train_pairs, test_pairs, pool_n: int) -> dict:
    """BLI P@1 on the held-out test. B arms: identity map (primary) + Procrustes refit
    (diagnostic). A: Procrustes on 0-5000 (primary; refit columns = the same)."""
    from align import bli_hits, fit_pair, gold_map
    in_s, in_t = wv.key_to_index, en_kv.key_to_index
    test_u = [(a, b) for a, b in test_pairs if a in in_s and b in in_t]
    gold = gold_map(test_u)
    test_w = list(dict.fromkeys(a for a, _ in test_u))
    if not test_w:
        raise SystemExit("ABORT: zero held-out test words in vocabulary")
    tr_u = [(a, b) for a, b in train_pairs if a in in_s and b in in_t]
    W, n_fit = fit_pair(wv, en_kv, tr_u)
    hn_r, hc_r, pool = bli_hits(wv, en_kv, W, test_w, gold, pool_n)
    if arm == "A":
        hn, hc, mp = hn_r, hc_r, "procrustes-muse0-5000"
    else:
        hn, hc, pool = bli_hits(wv, en_kv, None, test_w, gold, pool_n)
        mp = "identity-enmod-frame"
    return dict(map=mp, p1_nn=round(float(hn.mean()), 4), p1_csls=round(float(hc.mean()), 4),
                p1_nn_refit=round(float(hn_r.mean()), 4),
                p1_csls_refit=round(float(hc_r.mean()), 4),
                n_refit_pairs=n_fit, n_test_words=len(test_w), retrieval_pool=pool)


def save_slim(wv, words_extra, top: int, path: Path) -> None:
    from gensim.models import KeyedVectors
    keep = set(wv.index_to_key[:top]) | {w for w in words_extra if w in wv.key_to_index}
    keys = [w for w in wv.index_to_key if w in keep]          # frequency order kept
    idx = np.asarray([wv.key_to_index[w] for w in keys], dtype=np.int64)
    kv = KeyedVectors(vector_size=wv.vector_size)
    kv.add_vectors(keys, np.asarray(wv.vectors[idx], dtype=np.float32))
    for w, i in zip(keys, idx):
        kv.set_vecattr(w, "rank", int(i))
        kv.set_vecattr(w, "count", int(wv.get_vecattr(w, "count")))
    kv.save(str(path))


def save_full(wv, path: Path) -> None:
    from gensim.models import KeyedVectors
    kv = KeyedVectors(vector_size=wv.vector_size)
    kv.add_vectors(list(wv.index_to_key), np.asarray(wv.vectors, dtype=np.float32))
    for w in wv.index_to_key:
        kv.set_vecattr(w, "count", int(wv.get_vecattr(w, "count")))
    kv.save(str(path))


def bootstrap_corpus(corpus: Path, n_tokens: int, seed: int, tmp_dir: Path) -> tuple[Path, dict]:
    """Seed-deterministic line bootstrap shared across arms (atomic write, reused)."""
    from train_embed import write_bootstrap
    ensure_dir(tmp_dir)
    out = tmp_dir / f"{corpus.stem}.boot{n_tokens}.s{seed}.txt"
    rec = out.with_suffix(".json")
    if out.exists() and rec.exists():
        r = json.loads(rec.read_text())
        if r.get("boot_bytes") == out.stat().st_size and r.get("corpus_bytes") == corpus.stat().st_size:
            return out, dict(r, reused=True)
    part = out.with_name(out.name + f".part{os.getpid()}")
    r = write_bootstrap(corpus, part, n_tokens, seed)
    os.replace(part, out)
    r.update(boot_bytes=out.stat().st_size, corpus_bytes=corpus.stat().st_size,
             boot_seed=seed, boot_path=str(out))
    tmpj = rec.with_name(rec.name + f".part{os.getpid()}")
    tmpj.write_text(json.dumps(r, indent=2))
    os.replace(tmpj, rec)
    return out, dict(r, reused=False)


def run_signature(args, corpus: Path, anchors_sha) -> str:
    sig = dict(v=CKPT_VERSION, fmt=FORMAT_VERSION, arm=args.arm, seed=args.seed,
               boot_seed=args.boot_seed, boot=args.bootstrap_tokens, corpus=str(corpus),
               corpus_bytes=corpus.stat().st_size, dim=args.dim, window=args.window,
               negative=args.negative, sample=args.sample, min_count=args.min_count,
               max_final_vocab=args.max_final_vocab, epochs=args.epochs, alpha=args.alpha,
               min_alpha=args.min_alpha, anchors=anchors_sha, beta=args.pull_beta,
               en_kv=str(_abs(args.en_kv)), train_dict=str(_abs(args.train_dict)),
               o2o=args.one_to_one)
    if args.arm != "A":                 # 1b key; absent for A so A signatures are unchanged
        sig["init_scale"] = args.init_scale_norm
    return hashlib.sha256(json.dumps(sig, sort_keys=True).encode()).hexdigest()[:16]


def write_run_csv(path: Path, rows: list[dict], extra: dict, embeddings, dicts) -> None:
    from align import write_csv, write_sidecar
    write_csv(path, rows)
    write_sidecar(path, rows, extra=dict(extra, format_version=FORMAT_VERSION),
                  embeddings=embeddings, seed_dictionary=dicts)


# ---------------------------------------------------------------- train
def train(args) -> dict:
    from gensim.models import Word2Vec
    from gensim.models.word2vec import LineSentence
    from align import CSLS_VERSION, load_kv
    from train_embed import alpha_window, clear_checkpoint, save_checkpoint

    if args.arm in ("B1i", "B1ii") and not args.anchors:
        raise SystemExit(f"ABORT: --arm {args.arm} needs --anchors")
    if args.arm not in ("B1i", "B1ii") and args.anchors:
        raise SystemExit(f"ABORT: --anchors is only for B1i/B1ii (got --arm {args.arm})")
    if args.arm == "B1ii" and not (0.0 < args.pull_beta <= 1.0):
        raise SystemExit("ABORT: --pull-beta must be in (0, 1]")
    if args.init_scale_norm is not None and args.init_scale_norm < 0:
        raise SystemExit("ABORT: --init-scale-norm must be >= 0 (0 = raw)")
    if args.variant_label and args.arm not in ("B1i", "B1ii"):
        raise SystemExit("ABORT: --variant-label is only for B1i/B1ii")
    corpus = _abs(args.corpus)
    if not corpus.exists():
        raise SystemExit(f"FATAL: corpus not found: {corpus}")
    en_kv_path, tr_path, te_path = _abs(args.en_kv), _abs(args.train_dict), _abs(args.test_dict)
    tag = args.tag or f"{args.arm}_s{args.seed}"
    root = _abs(args.out_root)
    rdir = ensure_dir(root / tag)
    eval_dir = ensure_dir(_abs(args.eval_dir))
    csv_path = eval_dir / f"bli_{tag}.csv"
    if (rdir / "final.kv").exists() and not args.force:
        print(f"=== SKIP {tag}: {rdir/'final.kv'} exists (use --force to retrain)", flush=True)
        return json.loads((rdir / "meta.json").read_text())

    anchors = read_anchor_file(_abs(args.anchors)) if args.anchors else None
    anchors_sha = sha256_words(anchors) if anchors else None
    train_pairs, test_pairs = load_dicts(tr_path, te_path)
    test_src = {a for a, _ in test_pairs}
    anchor_count = anchor_count_label(len(anchors)) if anchors else None
    if anchors:
        assert_disjoint(anchors, test_src, "anchors")      # hard gate, before any training
        if len(anchors) < args.min_anchors:
            raise SystemExit(f"ABORT: {len(anchors)} anchors < --min-anchors {args.min_anchors} "
                             f"({anchor_count['label']}; no B1 launch)")

    meta = dict(format_version=FORMAT_VERSION, arm=args.arm, seed=args.seed, tag=tag,
                boot_seed=args.boot_seed, bootstrap_tokens=args.bootstrap_tokens,
                corpus=str(corpus), dim=args.dim, sg=1, window=args.window,
                negative=args.negative, sample=args.sample, min_count=args.min_count,
                max_final_vocab=args.max_final_vocab, epochs=args.epochs,
                alpha=args.alpha, min_alpha=args.min_alpha, workers=args.workers,
                en_kv=str(en_kv_path), train_dict=str(tr_path), test_dict=str(te_path),
                anchors_file=str(_abs(args.anchors)) if anchors else None,
                anchors_sha=anchors_sha, n_anchors_file=len(anchors) if anchors else 0,
                one_to_one=args.one_to_one, anchor_count=anchor_count,
                min_anchors=args.min_anchors if anchors else None,
                pull_beta=args.pull_beta if args.arm == "B1ii" else None,
                pull_label=("epoch-level proximal pull-back toward init (L2 approximation)"
                            if args.arm == "B1ii" else None),
                started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    if args.bootstrap_tokens:
        t0 = time.time()
        tcorp, brec = bootstrap_corpus(corpus, args.bootstrap_tokens, args.boot_seed,
                                       root / "_tmp")
        meta.update({f"boot_{k}" if not k.startswith("boot") else k: v for k, v in brec.items()})
        meta["boot_sec"] = round(time.time() - t0, 1)
        print(f"[{tag}] bootstrap {brec['boot_tokens_drawn']:,} tokens "
              f"({'reused' if brec['reused'] else 'drawn'}) -> {tcorp}", flush=True)
    else:
        tcorp = corpus
    signature = run_signature(args, tcorp, anchors_sha)
    en_kv = load_kv(en_kv_path)
    try:                       # BLI/CSLS BLAS threads stay inside the run's core budget
        from threadpoolctl import threadpool_limits
        threadpool_limits(args.workers)
    except ImportError:
        print(f"[{tag}] threadpoolctl missing: set OMP_NUM_THREADS={args.workers}", flush=True)
    sentences = LineSentence(str(tcorp), max_sentence_length=10_000)

    model, state = None, None
    sp = rdir / "run.ckpt.json"
    if sp.exists() and not args.no_resume:
        try:
            st = json.loads(sp.read_text())
            if st.get("signature") == signature and (rdir / st["dir"] / "model").exists():
                model, state = Word2Vec.load(str(rdir / st["dir"] / "model")), st
                model.workers = args.workers
                print(f"[{tag}] resumed from epoch {st['epochs_done']}", flush=True)
            else:
                print(f"[{tag}] checkpoint signature mismatch — starting fresh", flush=True)
        except Exception as e:                                   # truncated by a crash
            print(f"[{tag}] checkpoint unreadable ({e}) — starting fresh", flush=True)
            model, state = None, None

    if model is None:
        model = Word2Vec(vector_size=args.dim, sg=1, window=args.window, negative=args.negative,
                         sample=args.sample, min_count=args.min_count,
                         max_final_vocab=args.max_final_vocab, workers=args.workers,
                         seed=args.seed, alpha=args.alpha, min_alpha=args.min_alpha,
                         epochs=args.epochs)
        t0 = time.time()
        model.build_vocab(corpus_iterable=sentences)
        meta["vocab_build_sec"] = round(time.time() - t0, 1)
    meta["vocab_size"] = len(model.wv)
    meta["corpus_total_words"] = int(model.corpus_total_words)
    if meta["vocab_size"] == 0 or meta["corpus_total_words"] == 0:
        raise SystemExit(f"ABORT: zero usable vocab/tokens from {tcorp}")

    # --- init plan (deterministic from vocab + dictionaries; recomputed on resume)
    imap, istats = init_map(model.wv.key_to_index, en_kv.key_to_index, train_pairs, test_pairs,
                            args.one_to_one)
    meta.update(init_stats=istats)
    init_words = list(imap)
    init_idx = np.asarray([model.wv.key_to_index[w] for w in init_words], dtype=np.int64)
    if state is None:
        if args.arm != "A":
            src = np.asarray(en_kv.vectors[[en_kv.key_to_index[imap[w]] for w in init_words]],
                             dtype=np.float32)
            if src.shape[1] != args.dim:
                raise SystemExit(f"ABORT: EN dim {src.shape[1]} != --dim {args.dim}")
            src, iscale = scale_init(src, args.init_scale_norm)
            model.wv.vectors[init_idx] = src
        else:
            iscale = dict(target_mean_norm=None, factor=None, scaled=False,
                          note="A: random init, no EN copy, not scaled")
        init_vecs = np.asarray(model.wv.vectors[init_idx], dtype=np.float32).copy()
        np.savez(rdir / "init.npz", words=np.asarray(init_words), en=np.asarray(
            [imap[w] for w in init_words]), vectors=init_vecs, copied=args.arm != "A",
            init_scale=json.dumps(iscale))
    else:
        z = np.load(rdir / "init.npz")
        if list(z["words"]) != init_words:
            raise SystemExit("ABORT: init words differ from the checkpointed run")
        init_vecs = z["vectors"]
        iscale = json.loads(str(z["init_scale"])) if "init_scale" in z.files else None
    meta.update(init_scale=iscale)
    # summary key: a B arm with an unscaled EN init is the B0-raw-style ablation, never pooled
    variant = (f"{args.arm}-raw" if args.arm in B_ARMS and iscale and not iscale.get("scaled")
               else args.arm)
    if args.variant_label:   # own summary group, never pooled with the arm
        variant = args.variant_label
    meta.update(variant=variant)

    # --- anchoring
    if args.arm == "Ball":
        frozen = init_words
    elif args.arm in ("B1i", "B1ii"):
        miss = [w for w in anchors if w not in imap]
        if miss:
            raise SystemExit(f"ABORT: {len(miss)} anchors have no init position in this "
                             f"run (e.g. {miss[:5]})")
        frozen = anchors
    else:
        frozen = []
    assert_disjoint(frozen, test_src, "anchored words")
    pos = {w: i for i, w in enumerate(init_words)}
    anc_idx = np.asarray([model.wv.key_to_index[w] for w in frozen], dtype=np.int64)
    anc_init = init_vecs[[pos[w] for w in frozen]] if frozen else np.zeros((0, args.dim), np.float32)
    n_locked = set_lockf(model, anc_idx) if args.arm in ("B1i", "Ball") else set_lockf(model, [])
    meta.update(n_anchored=len(frozen), n_lockf_zero=n_locked,
                anchored_sha=sha256_words(frozen) if frozen else None,
                init_mean_norm=float(np.linalg.norm(init_vecs, axis=1).mean()) if len(init_vecs) else None)

    dict_words = set(init_words) | {a for a, _ in train_pairs} | test_src
    embeddings = [str(en_kv_path)]
    dicts = [str(tr_path.relative_to(REPO_ROOT)) if tr_path.is_relative_to(REPO_ROOT) else str(tr_path),
             str(te_path.relative_to(REPO_ROOT)) if te_path.is_relative_to(REPO_ROOT) else str(te_path)]

    def row(epoch: int, sec: float) -> dict:
        t_b = time.time()
        s = score_epoch(model.wv, en_kv, args.arm, train_pairs, test_pairs, args.pool)
        s["bli_sec"] = round(time.time() - t_b, 1)
        frz = (float(np.abs(model.wv.vectors[anc_idx] - anc_init).max()) if len(anc_idx) else "")
        r = dict(arm=args.arm, variant=variant, seed=args.seed, epoch=epoch, final=epoch == args.epochs, **s,
                 n_init_words=len(init_words),
                 init_scale_factor=(iscale or {}).get("factor") if args.arm != "A" else "",
                 n_anchored=len(frozen),
                 anchored_sha=meta["anchored_sha"] or "", anchor_max_abs_shift=frz,
                 vocab_size=meta["vocab_size"], boot_tokens=args.bootstrap_tokens,
                 epoch_sec=round(sec, 1), csls_version=CSLS_VERSION,
                 format_version=FORMAT_VERSION)
        print(f"[{tag}] epoch {epoch}: P@1 NN={r['p1_nn']} CSLS={r['p1_csls']} "
              f"(refit CSLS={r['p1_csls_refit']}, n={r['n_test_words']}) "
              f"anchor_shift={frz}", flush=True)
        return r

    def flush_csv(rows):
        write_run_csv(csv_path, rows, dict(
            run_tag=tag, arm=args.arm, variant=variant, seed=args.seed, run_dir=str(rdir),
            anchors_sha=anchors_sha, anchored_sha=meta["anchored_sha"],
            n_anchored=len(frozen), pull_beta=meta["pull_beta"], pull_label=meta["pull_label"],
            init_stats=istats, init_scale=iscale, anchor_count=anchor_count,
            boot_seed=args.boot_seed, bootstrap_tokens=args.bootstrap_tokens,
            statistic="final-epoch CSLS P@1 on MUSE es-en 5000-6500 (no best-epoch picking)",
            retrieval=f"ENmod top {args.pool} + gold; CSLS k=10",
            **(dict(min_anchors_override=args.min_anchors, floor=ANCHOR_TARGET[0],
                    gating=False, label="below-floor sensitivity, non-gating")
               if args.variant_label else {})), embeddings, dicts)

    if state is None:
        rows = [row(0, 0.0)]
        epochs_done, cum = 0, 0.0
        flush_csv(rows)
    else:
        rows, epochs_done, cum = state["rows"], int(state["epochs_done"]), float(state["train_sec"])

    for e in range(epochs_done, args.epochs):
        sa, ea = alpha_window(e, args.epochs, args.alpha, args.min_alpha)
        t = time.time()
        model.train(corpus_iterable=sentences, total_examples=model.corpus_count,
                    total_words=model.corpus_total_words, epochs=1,
                    start_alpha=sa, end_alpha=ea)
        if args.arm == "B1ii" and len(anc_idx):
            pull_back(model.wv.vectors, anc_idx, anc_init, args.pull_beta)
        dt = time.time() - t
        cum += dt
        print(f"[{tag}] epoch {e+1} trained in {dt:.1f}s alpha {sa:.5f}->{ea:.5f}", flush=True)
        rows.append(row(e + 1, dt))
        save_slim(model.wv, dict_words, args.slim_top, rdir / f"e{e+1}.kv")
        flush_csv(rows)
        save_checkpoint(model, rdir, "run", dict(signature=signature, epochs_done=e + 1,
                                                 train_sec=round(cum, 1), rows=rows))

    vecs = np.asarray(model.wv.vectors, dtype=np.float32)
    norms = np.linalg.norm(vecs, axis=1)
    meta.update(n_nonfinite_vectors=int((~np.isfinite(vecs)).any(axis=1).sum()),
                mean_vector_norm=float(norms.mean()), train_sec=round(cum, 1),
                tokens_per_sec=round(meta["corpus_total_words"] * args.epochs / max(cum, 1e-9)))
    if meta["n_nonfinite_vectors"] or not np.isfinite(meta["mean_vector_norm"]):
        raise SystemExit(f"ABORT: degenerate vectors {meta['n_nonfinite_vectors']} nonfinite")
    save_full(model.wv, rdir / "final.kv")
    meta["final_kv"] = str(rdir / "final.kv")
    meta["final_p1_csls"] = rows[-1]["p1_csls"]
    meta["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    (rdir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    clear_checkpoint(rdir, "run")
    if args.bootstrap_tokens:   # shared by every arm of this boot seed; never deleted here
        print(f"[{tag}] bootstrap corpus kept for the other arms: {tcorp}", flush=True)
    print(json.dumps({k: meta[k] for k in ("arm", "seed", "vocab_size", "train_sec",
                                           "final_p1_csls")}), flush=True)
    return meta


# ---------------------------------------------------------------- merge
def merge(args) -> Path:
    from align import write_csv, write_sidecar
    eval_dir = _abs(args.eval_dir)
    files = sorted(eval_dir.glob("bli_*.csv"))
    if not files:
        raise SystemExit(f"ABORT: no per-run CSVs under {eval_dir}")
    rows, runs = [], []
    for f in files:
        with f.open() as fh:
            rr = list(csv.DictReader(fh))
        if not rr or rr[0].get("format_version") != FORMAT_VERSION:
            raise SystemExit(f"ABORT: {f} is not {FORMAT_VERSION}")
        rows += rr
        runs.append(dict(csv=str(f), sha256=sha256_file(f), n_rows=len(rr),
                         epochs_done=max(int(r["epoch"]) for r in rr)))
    summary = {}
    vkey = lambda r: r.get("variant") or r["arm"]  # noqa: E731  (pre-1b CSVs: no variant)
    for v in list(ARMS) + sorted({vkey(r) for r in rows} - set(ARMS)):
        fin = [float(r["p1_csls"]) for r in rows if vkey(r) == v and r["final"] == "True"]
        if fin:
            summary[v] = dict(n_seeds=len(fin), mean=round(float(np.mean(fin)), 4),
                                sd=round(float(np.std(fin, ddof=1)), 4) if len(fin) > 1 else None)
    out = _abs(args.out)
    write_csv(out, rows)
    write_sidecar(out, rows, extra=dict(
        format_version=FORMAT_VERSION, directive="", runs=runs,
        final_epoch_p1_csls_by_arm=summary,
        note="descriptive only; the gate verdict is a later step; '<arm>-raw' = "
             "unscaled init"),
        embeddings=[str(EN_KV)], seed_dictionary=[str(MUSE_TRAIN.relative_to(REPO_ROOT)),
                                                  str(MUSE_TEST.relative_to(REPO_ROOT))])
    print(f"[merge] {len(rows)} rows from {len(files)} runs -> {out}\n{json.dumps(summary)}",
          flush=True)
    return out


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train")
    t.add_argument("--arm", choices=ARMS, required=True)
    t.add_argument("--seed", type=int, required=True)
    t.add_argument("--boot-seed", type=int, default=None, help="default = --seed")
    t.add_argument("--tag", default=None, help="default <arm>_s<seed>")
    t.add_argument("--corpus", default=str(ES_CORPUS))
    t.add_argument("--bootstrap-tokens", type=int, default=300_000_000, help="0 = whole corpus")
    t.add_argument("--en-kv", default=str(EN_KV))
    t.add_argument("--train-dict", default=str(MUSE_TRAIN))
    t.add_argument("--test-dict", default=str(MUSE_TEST))
    t.add_argument("--anchors", default=None, help="anchor word list (B1i/B1ii)")
    t.add_argument("--pull-beta", type=float, default=0.5, help="B1ii pull-back fraction")
    t.add_argument("--out-root", default=str(VB_DIR))
    t.add_argument("--eval-dir", default=str(EVAL_DIR))
    t.add_argument("--dim", type=int, default=300)
    t.add_argument("--window", type=int, default=5)
    t.add_argument("--negative", type=int, default=5)
    t.add_argument("--sample", type=float, default=1e-4)
    t.add_argument("--min-count", type=int, default=5)
    t.add_argument("--max-final-vocab", type=int, default=300_000)
    t.add_argument("--epochs", type=int, default=5)
    t.add_argument("--alpha", type=float, default=0.025)
    t.add_argument("--min-alpha", type=float, default=0.0001)
    t.add_argument("--workers", type=int, default=8)
    t.add_argument("--pool", type=int, default=200_000)
    t.add_argument("--slim-top", type=int, default=50_000)
    t.add_argument("--one-to-one", choices=("strict", "es-unique"), default="es-unique",
                   help="which 0-5000 entries get an EN init")
    t.add_argument("--init-scale-norm", type=float, default=INIT_SCALE_NORM,
                   help="B arms: one global scalar puts the init mean norm here "
                        "")
    t.add_argument("--min-anchors", type=int, default=ANCHOR_TARGET[0],
                   help="B1: abort below this many anchors")
    t.add_argument("--variant-label", default=None,
                   help="B1i/B1ii: own summary group, never pooled; "
                        "sidecar records the --min-anchors override")
    t.add_argument("--no-resume", action="store_true")
    t.add_argument("--force", action="store_true")
    m = sub.add_parser("merge")
    m.add_argument("--eval-dir", default=str(EVAL_DIR))
    m.add_argument("--out", default=str(MERGED_CSV))
    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.cmd == "train":
        if args.boot_seed is None:
            args.boot_seed = args.seed
        return train(args)
    return merge(args)


if __name__ == "__main__":
    main()
