"""Frozen source, split and pseudo-evidence contracts for the Hindi Bible study.

This module never turns model-derived links into bilingual gold labels.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import re
import unicodedata
import zipfile
from pathlib import Path

from paths import REPO_ROOT

ROOT = REPO_ROOT / "data/bible/hi_full_v1"
RAW = REPO_ROOT / "data/raw/hi_anchor_v1pilot"
SEED = "hi_full_v1:2026-10-25"
SCHEMA = "hi_full_v1.1"
TARGETS = {"train": 4096, "dev": 512, "test": 512}
VERSE = re.compile(r"^([A-Z0-9]{3}) (\d+):(\d+) (.*)$")
EN_WORD = re.compile(r"[A-Za-z]+(?:[’'][A-Za-z]+)?")
HI_WORD = re.compile(r"[\u0900-\u0963\u0971-\u097f]+")


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for part in iter(lambda: stream.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def stable(value) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def save_once(path: Path, value) -> None:
    data = (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode()
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Frozen artifact changed: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_vpl(path: Path, member: str) -> dict[str, str]:
    rows = {}
    with zipfile.ZipFile(path) as archive:
        for line_no, line in enumerate(archive.read(member).decode("utf-8-sig").splitlines(), 1):
            match = VERSE.fullmatch(line)
            if match is None:
                raise ValueError(f"Malformed verse {path}:{line_no}")
            book, chapter, verse, text = match.groups()
            key = f"{book} {int(chapter)}:{int(verse)}"
            if key in rows:
                raise ValueError(f"Duplicate key {key} in {path}")
            rows[key] = unicodedata.normalize("NFC", text.strip())
    return rows


def words(text: str, lang: str) -> list[dict]:
    pattern = EN_WORD if lang == "en" else HI_WORD
    return [{"word": m.group(), "start": m.start(), "end": m.end()} for m in pattern.finditer(text)]


def norm_text(text: str) -> str:
    return " ".join(w["word"].casefold() for w in words(unicodedata.normalize("NFC", text), "en"))


def shingles(text: str) -> set[str]:
    terms = norm_text(text).split()
    return {" ".join(terms[i:i + 5]) for i in range(max(1, len(terms) - 4))} if terms else set()


class Union:
    def __init__(self):
        self.parent = {}

    def find(self, item):
        self.parent.setdefault(item, item)
        if self.parent[item] != item:
            self.parent[item] = self.find(self.parent[item])
        return self.parent[item]

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)


def verse_components(rows: dict) -> list[list[str]]:
    """Group exact text and screened high-Jaccard English near duplicates."""
    union = Union()
    signatures = {}
    bands = collections.defaultdict(list)
    gram_cache = {}
    prime = (1 << 61) - 1
    for key in sorted(rows):
        union.find(key)
        en, hi = rows[key]["en"], rows[key]["hi"]
        for signature in (("en", norm_text(en)), ("hi", unicodedata.normalize("NFC", hi).casefold()), ("both", stable([en, hi]))):
            if signature in signatures:
                union.join(key, signatures[signature])
            else:
                signatures[signature] = key
        grams = shingles(en)
        if grams:
            hashed = [int.from_bytes(hashlib.blake2b(g.encode(), digest_size=8).digest(), "big") % prime for g in grams]
            minima = [min(((i * 257 + 1) * x + i * 193) % prime for x in hashed) for i in range(16)]
            candidates = set()
            for band in range(4):
                sig = (band, tuple(minima[band * 4:(band + 1) * 4]))
                candidates.update(bands[sig])
                bands[sig].append(key)
            for other in candidates:
                prior = gram_cache[other]
                if len(grams & prior) / len(grams | prior) >= 0.8:
                    union.join(key, other)
            gram_cache[key] = grams
    groups = collections.defaultdict(list)
    for key in sorted(rows):
        groups[union.find(key)].append(key)
    return list(groups.values())


def choose_splits(components: list[list[str]], targets=TARGETS) -> dict[str, list[str]]:
    ordered = sorted(components, key=lambda c: (-len(c), stable([SEED, min(c)])))
    splits = {name: [] for name in targets}
    for component in ordered:
        for name in ("train", "dev", "test"):
            if len(splits[name]) < targets[name]:
                splits[name].extend(component)
                break
    if any(len(splits[name]) < targets[name] for name in targets):
        raise ValueError("Insufficient duplicate-disjoint verse components")
    return splits


def source() -> dict:
    en_archive, hi_archive = RAW / "eng-web_vpl.zip", RAW / "hin2017_vpl.zip"
    expected = {"en": "121579501b0fa0f55aa5bb3a1d29688aa1e91d6f735966d376298a268673e30d", "hi": "cb275e738dfd30bed04ecf7697dee1c4f03b865f91cb4ff957d930e64e867cd9"}
    for side, path in (("en", en_archive), ("hi", hi_archive)):
        if sha(path) != expected[side]:
            raise ValueError(f"Source archive changed: {path}")
    en, hi = parse_vpl(en_archive, "eng-web_vpl.txt"), parse_vpl(hi_archive, "hin2017_vpl.txt")
    common = {key: {"en": en[key], "hi": hi[key]} for key in en.keys() & hi.keys() if en[key] and hi[key]}
    split = choose_splits(verse_components(common))
    selected = {key: common[key] for keys in split.values() for key in keys}
    save_once(ROOT / "verses.json", selected)
    save_once(ROOT / "splits.json", {"schema": SCHEMA, "seed": SEED, "targets": TARGETS, "algorithm": "exact bilingual/text identity; English 5-word shingle 16-minhash/4-band candidate screen then Jaccard >=0.8 union; largest components first, deterministic tie order; first groups to train/dev/test targets", "keys": split, "verse_text_sha256": sha(ROOT / "verses.json")})
    manifest = {"schema": SCHEMA, "source_archives": {"en": {"path": str(en_archive.relative_to(REPO_ROOT)), "sha256": expected["en"], "url": "https://ebible.org/Scriptures/eng-web_vpl.zip", "member": "eng-web_vpl.txt", "byte_range": [0, en_archive.stat().st_size - 1], "licence": "public domain"}, "hi": {"path": str(hi_archive.relative_to(REPO_ROOT)), "sha256": expected["hi"], "url": "https://ebible.org/Scriptures/hin2017_vpl.zip", "member": "hin2017_vpl.txt", "byte_range": [0, hi_archive.stat().st_size - 1], "licence": "CC BY-SA 4.0", "attribution": "© 2017, 2018, 2019 Bridge Connectivity Solutions"}}, "common_nonempty": len(common), "selected": len(selected), "splits_sha256": sha(ROOT / "splits.json"), "verses_sha256": sha(ROOT / "verses.json"), "parallel_edition_check": "One explicitly named Hindi and one explicitly named English edition; no other edition is mixed. Exact and screened near-duplicate groups remain in a single split."}
    save_once(ROOT / "source_manifest.json", manifest)
    return {"selected": len(selected), "split_counts": {k: len(v) for k, v in split.items()}, "manifest_sha256": sha(ROOT / "source_manifest.json")}


def background() -> dict:
    indic_path = REPO_ROOT / "data/raw/indiccorp/hi/manifest.json"
    wiki_path = REPO_ROOT / "data/raw/wiki/hi/manifest.json"
    indic, wiki = load(indic_path), load(wiki_path)
    ranges = []
    for item in indic["ranges"]:
        if item["bytes"] != item["byte_range"][1] - item["byte_range"][0] + 1:
            raise ValueError("IndicCorp range length mismatch")
        ranges.append({"path": item["file"], "upstream_shard": item["shard"], "upstream_byte_range_inclusive": item["byte_range"], "bytes": item["bytes"], "sha256": item["sha256"], "status": "pending independent rehash"})
    record = {"schema": SCHEMA, "indiccorp": {"manifest_path": str(indic_path.relative_to(REPO_ROOT)), "manifest_sha256": sha(indic_path), "licence": "CC0 per ai4bharat/IndicCorpV2 dataset card", "card": "https://huggingface.co/datasets/ai4bharat/IndicCorpV2", "ranges": ranges, "clean_path": indic["clean_file"], "clean_sha256": None}, "hiwiki": {"manifest_path": str(wiki_path.relative_to(REPO_ROOT)), "manifest_sha256": sha(wiki_path), "licence": "Wikipedia text: CC BY-SA 4.0 / GFDL; article exceptions possible", "notice": "https://dumps.wikimedia.org/legal.html", "dump_path": wiki["dump_file"], "dump_sha256": wiki["dump_sha256"], "dump_byte_range_inclusive": [0, wiki["dump_bytes"] - 1], "clean_path": wiki["clean_file"], "clean_sha256": None}, "fit_allowed_only_after_rehash": True}
    save_once(ROOT / "background_manifest.json", record)
    return {"ranges": len(ranges), "manifest_sha256": sha(ROOT / "background_manifest.json")}


def en_family(word: str) -> str:
    w = word.casefold().replace("’", "'").strip("'")
    if w.endswith("'s"):
        w = w[:-2]
    for suffix in ("ies", "ing", "ed", "es", "s"):
        if len(w) > len(suffix) + 3 and w.endswith(suffix):
            return w[:-len(suffix)] + ("y" if suffix == "ies" else "")
    return w


def hi_family(word: str) -> str:
    w = unicodedata.normalize("NFC", word).casefold()
    for suffix in ("ियों", "ियाँ", "िया", "ों", "ें", "ो", "े", "ी", "ा"):
        if len(w) > len(suffix) + 2 and w.endswith(suffix):
            return w[:-len(suffix)]
    return w


def links_to_families(links: list[dict]) -> dict[str, str]:
    union = Union()
    for row in links:
        union.join("en:" + en_family(row["en"]["word"]), "hi:" + hi_family(row["hi"]["word"]))
    return {row["pair_id"]: union.find("en:" + en_family(row["en"]["word"])) for row in links}


def validate_link(row: dict, verses: dict, splits: dict) -> None:
    if row["verse"] not in splits[row["verse_split"]]:
        raise ValueError("Link verse in wrong split")
    for side in ("en", "hi"):
        span = row[side]
        text = verses[row["verse"]][side]
        if not (0 <= span["start"] < span["end"] <= len(text)) or text[span["start"]:span["end"]] != span["word"]:
            raise ValueError(f"Invalid {side} offset")
    if not (0 <= row["confidence"] <= 1) or not math.isfinite(row["confidence"]):
        raise ValueError("Invalid confidence")
    if row["pair_id"] != stable([en_family(row["en"]["word"]), hi_family(row["hi"]["word"])]):
        raise ValueError("Pair ID drift")
    if row["occurrence_id"] != stable([row["verse"], row["en"]["start"], row["hi"]["start"], row["pair_id"]]):
        raise ValueError("Occurrence ID drift")


def finalize(links_path: Path) -> dict:
    verify()
    verses, split = load(ROOT / "verses.json"), load(ROOT / "splits.json")["keys"]
    mining = load(ROOT / "mining_manifest.json")
    if mining["schema"] != SCHEMA or mining["source_manifest_sha256"] != sha(ROOT / "source_manifest.json") or mining["splits_sha256"] != sha(ROOT / "splits.json") or mining["links_sha256"] != sha(links_path) or mining["max_verses"] is not None:
        raise ValueError("Incomplete or drifted mining contract")
    links = load(links_path)
    if not isinstance(links, list):
        raise ValueError("Expected list of links")
    for row in links:
        validate_link(row, verses, split)
        if row.get("evidence") != "pseudo" or row.get("confidence_kind") != "mutual_argmax_indicator" or row.get("failure_reason") is not None:
            raise ValueError("Invalid pseudo-link evidence")
        if row.get("frequency_bin") not in {"low", "mid", "high"} or row.get("ambiguity_bin") not in {"single", "multi"} or row.get("en_pos_heuristic") not in {"proper", "other"}:
            raise ValueError("Missing link strata")
    if len({r["occurrence_id"] for r in links}) != len(links):
        raise ValueError("Duplicate occurrences")
    families = links_to_families(links)
    family_split = {}
    for family in set(families.values()):
        bucket = int(stable([SEED, family])[:8], 16) % 10
        family_split[family] = "train" if bucket < 8 else ("dev" if bucket == 8 else "test")
    eligible = [dict(row, family_id=families[row["pair_id"]], family_split=family_split[families[row["pair_id"]]]) for row in links if row["verse_split"] == family_split[families[row["pair_id"]]]]
    counts = collections.Counter(r["pair_id"] for r in eligible if r["family_split"] == "train")
    train = [r for r in eligible if r["family_split"] == "train" and counts[r["pair_id"]] >= 5]
    evaluations = {s: [r for r in eligible if r["family_split"] == s] for s in ("dev", "test")}
    pools = {}
    for s, rows in evaluations.items():
        unique = {r["pair_id"]: r for r in sorted(rows, key=lambda r: stable([SEED, s, r["occurrence_id"]]))}
        positives = list(unique.values())[:128]
        pools[s] = [{"occurrence_id": r["occurrence_id"], "pair_id": r["pair_id"], "verse": r["verse"], "family_id": r["family_id"], "hard_negative_pair_id": next((q["pair_id"] for q in unique.values() if q["pair_id"] != r["pair_id"] and q["en_pos_heuristic"] == r["en_pos_heuristic"] and q["frequency_bin"] == r["frequency_bin"] and q["family_id"] != r["family_id"]), None)} for r in positives]
    feasibility = "READY" if len({r["pair_id"] for r in train}) >= 100 and all(len(pools[s]) >= 64 and sum(x["hard_negative_pair_id"] is not None for x in pools[s]) >= 64 for s in pools) else "NULL_INSUFFICIENT_FAMILY_DISJOINT_LINKS"
    descriptive = {s: [r["occurrence_id"] for r in sorted((r for r in links if r["verse_split"] == s), key=lambda r: stable([SEED, "descriptive", r["occurrence_id"]]))[:64]] for s in ("dev", "test")}
    record = {"schema": SCHEMA, "links_sha256": sha(links_path), "splits_sha256": sha(ROOT / "splits.json"), "train_occurrences": len(train), "train_pair_types": len({r["pair_id"] for r in train}), "train_occurrence_ids": [r["occurrence_id"] for r in train], "dev_pool": pools["dev"], "test_pool": pools["test"], "r8_comparable_verse_only_occurrence_ids": descriptive, "feasibility": feasibility, "label_status": "unlabelled pseudo-evidence"}
    save_once(ROOT / "anchor_contract.json", record)
    # A blind packet requires enough candidates; no fabricated filler rows.
    if all(len(pools[s]) >= 25 for s in pools):
        candidates = []
        for s in ("dev", "test"):
            by_occurrence = {r["occurrence_id"]: r for r in evaluations[s]}
            bins = collections.defaultdict(list)
            for p in pools[s]:
                row = by_occurrence[p["occurrence_id"]]
                bins[(row["frequency_bin"], row["ambiguity_bin"])].append(row)
            # Interleave populated strata; deterministic inside each stratum.
            ordered = []
            for index in range(max(map(len, bins.values()))):
                for key in sorted(bins):
                    if index < len(bins[key]):
                        ordered.append(bins[key][index])
            candidates.extend(ordered[:25])
        packet = []
        proposal_key = []
        for r in candidates:
            positive_id = stable(["audit", r["occurrence_id"], "positive"])
            packet.append({"item_id": positive_id, "en": r["en"]["word"], "en_context": verses[r["verse"]]["en"], "hi": r["hi"]["word"], "frequency_bin": r["frequency_bin"], "ambiguity_bin": r["ambiguity_bin"], "judge_label": None})
            proposal_key.append({"item_id": positive_id, "construction": "model_pseudo_link", "occurrence_id": r["occurrence_id"]})
            other = next((q for q in evaluations[r["verse_split"]] if q["pair_id"] != r["pair_id"] and q["en_pos_heuristic"] == r["en_pos_heuristic"] and q["frequency_bin"] == r["frequency_bin"] and families[q["pair_id"]] != families[r["pair_id"]]), None)
            if other is None:
                break
            negative_id = stable(["audit", r["occurrence_id"], "negative"])
            packet.append({"item_id": negative_id, "en": r["en"]["word"], "en_context": verses[r["verse"]]["en"], "hi": other["hi"]["word"], "frequency_bin": r["frequency_bin"], "ambiguity_bin": r["ambiguity_bin"], "judge_label": None})
            proposal_key.append({"item_id": negative_id, "construction": "constructed_hard_negative_unverified", "occurrence_id": r["occurrence_id"], "negative_occurrence_id": other["occurrence_id"]})
        if len(packet) == 100:
            packet.sort(key=lambda r: stable([SEED, r["item_id"]]))
            save_once(ROOT / "audit_packet.json", {"schema": SCHEMA, "status": "blinded, awaiting independent bilingual judgments", "source_attribution": "English context: World English Bible Classic, public domain; Hindi proposals: Indian Revised Version Hindi 2019, © 2017–2019 Bridge Connectivity Solutions, CC BY-SA 4.0", "items": packet})
            save_once(ROOT / "audit_proposal_key.json", {"schema": SCHEMA, "status": "model proposals and construction, not gold bilingual labels; keep from annotator", "packet_sha256": sha(ROOT / "audit_packet.json"), "items": proposal_key})
    return {"feasibility": feasibility, "train_occurrences": len(train), "dev": len(pools["dev"]), "test": len(pools["test"]), "audit_packet": (ROOT / "audit_packet.json").exists()}


def verify() -> dict:
    manifest, split, verses = load(ROOT / "source_manifest.json"), load(ROOT / "splits.json"), load(ROOT / "verses.json")
    if sha(ROOT / "splits.json") != manifest["splits_sha256"] or sha(ROOT / "verses.json") != manifest["verses_sha256"] or sha(ROOT / "verses.json") != split["verse_text_sha256"]:
        raise ValueError("Source/split contract drift")
    for source in manifest["source_archives"].values():
        if sha(REPO_ROOT / source["path"]) != source["sha256"]:
            raise ValueError("Pinned source archive drift")
    assigned = [k for keys in split["keys"].values() for k in keys]
    if len(assigned) != len(set(assigned)) or set(assigned) != set(verses):
        raise ValueError("Verse split overlap")
    group_map = {k: s for s, keys in split["keys"].items() for k in keys}
    for group in verse_components(verses):
        if len({group_map[k] for k in group}) != 1:
            raise ValueError("Duplicate or near-duplicate crossing")
    return {"verses": len(verses), "split_counts": {s: len(v) for s, v in split["keys"].items()}, "manifest_sha256": sha(ROOT / "source_manifest.json")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["source", "background", "finalize", "verify"])
    parser.add_argument("--links", type=Path)
    args = parser.parse_args()
    result = source() if args.command == "source" else background() if args.command == "background" else finalize(args.links) if args.command == "finalize" and args.links else verify() if args.command == "verify" else parser.error("--links required")
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
