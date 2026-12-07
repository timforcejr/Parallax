"""cross-check — temporal referencing (Dubossarsky et al. 2019), EN era axis.

Alignment-free alternative to Procrustes: build ONE joint corpus from the three
EN era corpora in which every occurrence of a *target* word is rewritten with an
era tag (`love_en1600`, `love_enmod`, ...) while all context words stay shared.
Training one model on that corpus puts every era-slice of a target word in the
same space by construction, so drift = 1 - cos(w_src_era, w_tgt_era) needs no
rotation and cannot be an artefact of a fitted map.

**Documented shortcut (class-scale budget).** Full temporal referencing over the
1.9 B-token EN stack would cost ~2 days of CPU. This runs a document-strided
subsample of `--tokens-per-era` (default 60 M) per era with word2vec skip-gram
instead of fastText (targets are in-vocabulary by construction — subwords are
not needed, and subword sharing would in fact leak signal between era-tagged
forms). The cross-check still tests the failure mode it is there for: whether
the Procrustes drift ranking reflects real contextual change or the rotation /
frequency artefacts, since this estimator uses no rotation at all. Its absolute
drift values are noisier than the full-size models' and are *not* reported as
headline numbers — only the ranking enters G-E5.

Target set: a rank-stratified sample (`--max-targets`, default 1,000) of the
vocabulary shared by all three EN cells, skipping the `--exclude-top` most
frequent words. Tagging *all* 3,979 shared words was tried first and rejected —
it tagged 82% of all tokens, which makes the contexts era-specific too and
silently destroys the shared-context assumption the method rests on.

    python -u src/temporal_ref.py [--tokens-per-era 60000000] [--epochs 5]

Writes outputs/eval/tempref_drift.csv + a rule-5 sidecar; the tagged corpus and
the joint model stay under data/clean/ and models/era/tempref/ (gitignored).
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from align import EN_CELLS, TARGET_CELL, load_kv, shared_ranked, write_csv, write_sidecar  # noqa: E402
from paths import DATA_CLEAN, MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

CELL_CORPUS = {"en1600": "en1600.txt", "en1885": "en1885.txt", "enmod": "enwiki.txt"}
BYTES_PER_TOKEN = 5.4  # measured on data/clean/en1600.txt and en1885.txt
JOINT_TXT = DATA_CLEAN / "tempref_en_joint.txt"
TR_DIR = MODELS / "era" / "tempref"


def build_joint(targets: set[str], tokens_per_era: int, out: Path) -> dict:
    stats = {}
    with out.open("w", encoding="utf-8") as fo:
        for cell, name in CELL_CORPUS.items():
            src = DATA_CLEAN / name
            stride = max(1, round(src.stat().st_size / (tokens_per_era * BYTES_PER_TOKEN)))
            tag = "_" + cell
            kept = tagged = 0
            t0 = time.time()
            with src.open(encoding="utf-8", errors="replace") as fi:
                for i, line in enumerate(fi):
                    if i % stride:
                        continue
                    toks = line.split()
                    for j, w in enumerate(toks):
                        if w in targets:
                            toks[j] = w + tag
                            tagged += 1
                    kept += len(toks)
                    fo.write(" ".join(toks))
                    fo.write("\n")
                    if kept >= tokens_per_era:
                        break
            stats[cell] = dict(stride=stride, tokens=kept, tagged=tagged,
                               tagged_frac=round(tagged / max(kept, 1), 4),
                               build_sec=round(time.time() - t0, 1))
            print(f"[tr] {cell}: stride {stride}, {kept:,} tokens, {tagged:,} tagged "
                  f"({100 * tagged / max(kept, 1):.1f}% — contexts must stay mostly shared) "
                  f"({stats[cell]['build_sec']}s)", flush=True)
    return stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokens-per-era", type=int, default=60_000_000)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--dim", type=int, default=300)
    ap.add_argument("--workers", type=int, default=30)
    ap.add_argument("--rank-max", type=int, default=10_000)
    ap.add_argument("--max-targets", type=int, default=1_000)
    ap.add_argument("--exclude-top", type=int, default=500,
                    help="skip the N most frequent shared words: tagging them would make most "
                         "CONTEXT tokens era-specific and break temporal referencing")
    ap.add_argument("--reuse-corpus", action="store_true")
    args = ap.parse_args()

    fulls = {c: load_kv(MODELS / "era" / c / "full.kv") for c in EN_CELLS}
    cand = shared_ranked(fulls, args.rank_max)[args.exclude_top:]
    # rank-stratified deterministic sample: keeps contexts overwhelmingly shared
    # (tagging all 3,979 shared words tagged 82% of tokens — measured, rejected)
    step = max(1, len(cand) // args.max_targets)
    targets = cand[::step][:args.max_targets]
    print(f"[tr] {len(targets)} era-tagged target words (rank-stratified sample of the "
          f"{len(cand)} shared top-{args.rank_max} EN words below rank {args.exclude_top})",
          flush=True)
    tset = set(targets)

    ensure_dir(JOINT_TXT.parent)
    stats = ({} if (args.reuse_corpus and JOINT_TXT.exists())
             else build_joint(tset, args.tokens_per_era, JOINT_TXT))

    from gensim.models import Word2Vec
    t0 = time.time()
    m = Word2Vec(corpus_file=str(JOINT_TXT), vector_size=args.dim, sg=1, window=5, min_count=5,
                 negative=5, sample=1e-4, epochs=args.epochs, workers=args.workers, seed=1)
    train_sec = round(time.time() - t0, 1)
    print(f"[tr] trained joint model: vocab {len(m.wv.index_to_key):,}, {train_sec}s", flush=True)
    ensure_dir(TR_DIR)
    m.wv.save(str(TR_DIR / "joint.kv"))

    wv = m.wv
    rows = []
    for src in ("en1600", "en1885"):
        n_ok = 0
        for w in targets:
            a, b = f"{w}_{src}", f"{w}_{TARGET_CELL}"
            if a in wv.key_to_index and b in wv.key_to_index:
                d = 1.0 - float(np.dot(wv[a] / np.linalg.norm(wv[a]), wv[b] / np.linalg.norm(wv[b])))
                rows.append(dict(word=w, src_cell=src, tgt_cell=TARGET_CELL,
                                 method="temporal-referencing", drift=round(d, 5),
                                 count_src=int(wv.get_vecattr(a, "count")),
                                 count_tgt=int(wv.get_vecattr(b, "count"))))
                n_ok += 1
        print(f"[tr] {src}->{TARGET_CELL}: {n_ok} words with both era tags in vocab", flush=True)

    out = OUTPUTS_EVAL / "tempref_drift.csv"
    write_csv(out, rows)
    write_sidecar(out, rows, extra=dict(
        variant_tag="temporal referencing (Dubossarsky 2019), subsampled proxy",
        shortcut="document-strided subsample per era + word2vec skip-gram instead of full-size "
                 "fastText; ranking-only use, never a headline drift number",
        tokens_per_era=args.tokens_per_era, epochs=args.epochs, dim=args.dim,
        n_targets=len(targets), exclude_top=args.exclude_top, corpus_stats=stats, train_sec=train_sec,
        joint_vocab=len(wv.index_to_key), joint_model=str((TR_DIR / "joint.kv").relative_to(REPO_ROOT)),
        tagged_corpus=str(JOINT_TXT.relative_to(REPO_ROOT)),
        sha256_csv=hashlib.sha256(out.read_bytes()).hexdigest()),
        embeddings=[str((TR_DIR / "joint.kv").relative_to(REPO_ROOT))], seed_dictionary=None)
    print(f"[tr] wrote {out} ({len(rows)} rows)", flush=True)


if __name__ == "__main__":
    main()
