"""— build the shared, frequency-filtered T-M test (and matching train) split for
G-E6.

T-M rule, applied literally:
  1. MUSE es-en pairs (align.load_muse, lowercased).
  2. A pair is ELIGIBLE iff its ES word has corpus count >= k (default 50) in ESmod
     AND its EN word has count >= k in EACH of EN1600, EN1885, ENmod.
  3. ELIGIBLE ES WORDS = the set of ES words with >=1 eligible pair, sorted by ESmod
     frequency (descending count; ties broken alphabetically for determinism).
  4. 1-indexed positions 5, 10, 15, ... in that order are TEST; everything else TRAIN.
  5. GOLD for an eligible ES word = every EN word from an eligible pair for that ES
     word (so train, test and gold are identical for all three EN targets — the
     eligibility filter already required all three target counts).

No tuning knob beyond k (fixed at 50 by the directive); this module does not pick k.

    python -u src/tm_dict.py --k 50 --out-dir data/dict/muse_tm
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import MODELS, REPO_ROOT, ensure_dir  # noqa: E402

EN_CELLS = ("en1600", "en1885", "enmod")


def build_tm(pairs: list[tuple[str, str]], es_counts: dict[str, int],
             en_counts_by_cell: dict[str, dict[str, int]], k: int = 50):
    """Pure function, no I/O — takes counts as plain dicts so it is unit-testable
    without loading real KeyedVectors. Returns a dict with train/test pairs (sorted,
    deterministic), the eligible-word ranking and stats."""
    cells = list(en_counts_by_cell)
    pairs = [(a.lower(), b.lower()) for a, b in pairs]
    gold: dict[str, set[str]] = defaultdict(set)
    for es, en in pairs:
        if es_counts.get(es, 0) < k:
            continue
        if any(en_counts_by_cell[c].get(en, 0) < k for c in cells):
            continue
        gold[es].add(en)

    eligible_words = sorted(gold, key=lambda w: (-es_counts[w], w))
    test_words = [w for i, w in enumerate(eligible_words, start=1) if i % 5 == 0]
    train_words = [w for i, w in enumerate(eligible_words, start=1) if i % 5 != 0]

    def expand(words):
        return [(w, en) for w in words for en in sorted(gold[w])]

    train_pairs, test_pairs = expand(train_words), expand(test_words)
    stats = dict(k=k, n_muse_pairs=len(pairs), n_eligible_words=len(eligible_words),
                 n_train_words=len(train_words), n_test_words=len(test_words),
                 n_train_pairs=len(train_pairs), n_test_pairs=len(test_pairs))
    return dict(train_pairs=train_pairs, test_pairs=test_pairs,
                eligible_words=eligible_words, gold={w: sorted(v) for w, v in gold.items()},
                stats=stats)


def _write_pairs(path: Path, pairs: list[tuple[str, str]]) -> None:
    """src-en order (one 'es en' pair per line, MUSE hi-en.txt convention) so
    align.py's load_seed_dict(order='src-en') reads it without modification."""
    ensure_dir(path.parent)
    path.write_text("\n".join(f"{es} {en}" for es, en in pairs) + "\n", encoding="utf-8")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--k", type=int, default=50)
    ap.add_argument("--model-dir", default=None, help="default models/era")
    ap.add_argument("--out-dir", default="data/dict/muse_tm")
    ap.add_argument("--also", default=None,
                    help="extra path (e.g. data/dicts) to also receive copies named "
                         "muse_shared_k50.{train,test}.txt, for directive-text path compat")
    args = ap.parse_args()

    import align  # local import: heavy (gensim) and only needed for real runs
    era_dir = Path(args.model_dir) if args.model_dir else MODELS / "era"
    esmod = align.load_kv(era_dir / "esmod" / "full.kv")
    en_kvs = {c: align.load_kv(era_dir / c / "full.kv") for c in EN_CELLS}

    es_counts = {w: int(esmod.get_vecattr(w, "count")) for w in esmod.index_to_key}
    en_counts = {c: {w: int(kv.get_vecattr(w, "count")) for w in kv.index_to_key}
                 for c, kv in en_kvs.items()}
    pairs = align.load_muse()

    result = build_tm(pairs, es_counts, en_counts, k=args.k)

    out_dir = REPO_ROOT / args.out_dir if not Path(args.out_dir).is_absolute() \
        else Path(args.out_dir)
    train_path, test_path = out_dir / "train.txt", out_dir / "test.txt"
    _write_pairs(train_path, result["train_pairs"])
    _write_pairs(test_path, result["test_pairs"])
    built_at = datetime.now(timezone.utc).isoformat()
    test_sha = sha256(test_path)
    train_sha = sha256(train_path)

    manifest = dict(
        rule="the project plan Sec8.1 G-E6 T-M (re-registered 2026-09-26): MUSE es-en "
             "pairs lowercased; eligible iff ES count>=k in ESmod and EN count>=k in "
             "EACH of EN1600/EN1885/ENmod; eligible ES words sorted by ESmod frequency "
             "(desc, alpha tiebreak); every 5th (1-indexed positions 5,10,...) -> test, "
             "rest -> train; gold = all eligible EN translations per ES word (identical "
             "train/test/gold for all 3 targets).",
        k=args.k, built_at_utc=built_at,
        stats=result["stats"],
        train_file="/".join(train_path.relative_to(REPO_ROOT).parts),
        test_file="/".join(test_path.relative_to(REPO_ROOT).parts),
        train_sha256=train_sha, test_sha256=test_sha,
        source_kvs={c: "/".join((era_dir / c / "full.kv").relative_to(REPO_ROOT).parts)
                    for c in ("esmod", *EN_CELLS)},
        seed_dictionary=str(align.MUSE_DICT.relative_to(REPO_ROOT)),
        ambiguity_notes=[
            "'sorted by ESmod frequency' read as descending count (most frequent "
            "first), matching align.freq_split's rank convention elsewhere in this "
            "file; alphabetical tiebreak added for determinism (frequency ties not "
            "specified by the rule).",
            "'every 5th' read as 1-indexed positions 5, 10, 15, ... exactly as written "
            "in the directive text, over the eligible-word ranking (not over all MUSE "
            "pairs or all ES vocabulary).",
        ],
    )
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"[tm_dict] k={args.k} eligible={result['stats']['n_eligible_words']} "
          f"train_words={result['stats']['n_train_words']} "
          f"test_words={result['stats']['n_test_words']} "
          f"test_sha256={test_sha}", flush=True)
    print(f"[tm_dict] wrote {train_path}, {test_path}, {manifest_path}", flush=True)

    if args.also:
        also_dir = REPO_ROOT / args.also if not Path(args.also).is_absolute() \
            else Path(args.also)
        ensure_dir(also_dir)
        also_train = also_dir / "muse_shared_k50.train.txt"
        also_test = also_dir / "muse_shared_k50.test.txt"
        also_train.write_text(train_path.read_text(encoding="utf-8"), encoding="utf-8")
        also_test.write_text(test_path.read_text(encoding="utf-8"), encoding="utf-8")
        assert sha256(also_test) == test_sha and sha256(also_train) == train_sha
        print(f"[tm_dict] also wrote {also_train}, {also_test} (byte-identical copies)",
              flush=True)


if __name__ == "__main__":
    main()
