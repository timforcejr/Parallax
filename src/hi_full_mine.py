"""Offline SimAlign mining; every output link remains unlabelled pseudo-evidence."""
from __future__ import annotations

import argparse
import collections
import json
from pathlib import Path

from hi_full_contract import ROOT, REPO_ROOT, SCHEMA, SEED, en_family, hi_family, load, save_once, sha, stable, validate_link, verify, words

OUTPUT = ROOT / "pseudo_links.json"


def pinned_model() -> dict:
    manifest = load(REPO_ROOT / "models/hf/manifest.json")
    entry = next(m for m in manifest["models"] if m["id"] == "xlm-roberta-base")
    path = REPO_ROOT / "models/hf/cache/hub" / "models--xlm-roberta-base" / "snapshots" / entry["revision"]
    if not (path / "config.json").is_file():
        raise FileNotFoundError(f"Pinned model absent: {path}")
    weight = "model.safetensors" if (path / "model.safetensors").is_file() else "pytorch_model.bin"
    return {"id": "xlm-roberta-base", "revision": entry["revision"], "path": str(path.relative_to(REPO_ROOT)), "config_sha256": sha(path / "config.json"), "weights_sha256": sha(path / weight), "layer": 8, "matching": "bidirectional argmax intersection", "confidence_definition": "1.0 for mutual argmax agreement; no probability calibration"}


def mine(max_verses: int | None = None) -> dict:
    verify()
    if OUTPUT.exists():
        raise FileExistsError(f"Immutable output exists: {OUTPUT}")
    from simalign import SentenceAligner

    spec = pinned_model()
    aligner = SentenceAligner(model=str(REPO_ROOT / spec["path"]), token_type="bpe", matching_methods="a", device="cpu", layer=8)
    verses, splits = load(ROOT / "verses.json"), load(ROOT / "splits.json")["keys"]
    split_of = {key: split for split, keys in splits.items() for key in keys}
    keys = sorted(verses, key=lambda k: stable([SEED, "mine", k]))
    if max_verses is not None:
        keys = keys[:max_verses]
    rows, failures = [], []
    for key in keys:
        en, hi = words(verses[key]["en"], "en"), words(verses[key]["hi"], "hi")
        if not en or not hi:
            failures.append({"verse": key, "reason": "no_word_tokens"})
            continue
        try:
            # SimAlign's intersection is the mutual argmax set.
            pairs = aligner.get_word_aligns([x["word"] for x in hi], [x["word"] for x in en])["inter"]
        except Exception as exc:
            failures.append({"verse": key, "reason": "aligner_error", "error_class": type(exc).__name__})
            continue
        for hi_i, en_i in sorted(pairs):
            if not (0 <= en_i < len(en) and 0 <= hi_i < len(hi)):
                raise ValueError(f"Aligner out-of-bounds link {key}")
            e, h = en[en_i], hi[hi_i]
            pair = stable([en_family(e["word"]), hi_family(h["word"])])
            row = {"verse": key, "verse_split": split_of[key], "en": e, "hi": h, "pair_id": pair, "occurrence_id": stable([key, e["start"], h["start"], pair]), "confidence": 1.0, "confidence_kind": "mutual_argmax_indicator", "en_pos_heuristic": "proper" if e["word"][0].isupper() else "other", "evidence": "pseudo", "failure_reason": None}
            validate_link(row, verses, splits)
            rows.append(row)
    if not rows:
        raise ValueError(f"No usable pseudo-links; failed verses: {len(failures)}/{len(keys)}")
    freq = collections.Counter(r["pair_id"] for r in rows)
    ambiguity = collections.defaultdict(set)
    for r in rows:
        ambiguity[en_family(r["en"]["word"])].add(hi_family(r["hi"]["word"]))
    for r in rows:
        n = freq[r["pair_id"]]
        r["frequency"] = n
        r["frequency_bin"] = "low" if n < 5 else "mid" if n < 20 else "high"
        a = len(ambiguity[en_family(r["en"]["word"])])
        r["ambiguity_count"] = a
        r["ambiguity_bin"] = "single" if a == 1 else "multi"
    save_once(OUTPUT, rows)
    save_once(ROOT / "mining_manifest.json", {"schema": SCHEMA, "source_manifest_sha256": sha(ROOT / "source_manifest.json"), "splits_sha256": sha(ROOT / "splits.json"), "model": spec, "links_sha256": sha(OUTPUT), "links": len(rows), "failure_count": len(failures), "failures": failures, "max_verses": max_verses, "status": "unlabelled pseudo-evidence; pretrained Bible exposure unknown; same XLM-R family as pilot teacher"})
    return {"links": len(rows), "failures": len(failures), "links_sha256": sha(OUTPUT)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-verses", type=int)
    args = parser.parse_args()
    print(json.dumps(mine(args.max_verses), sort_keys=True))
