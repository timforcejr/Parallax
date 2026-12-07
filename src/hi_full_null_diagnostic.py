"""Read-only graph and attrition diagnosis for a frozen bilingual link contract.

Filtered views are sensitivity analyses. They do not define a new split or pool.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hi_full_contract import ROOT, SEED, en_family, hi_family, stable

INPUT_NAMES = ("source_manifest.json", "splits.json", "pseudo_links.json", "mining_manifest.json", "anchor_contract.json")
FUNCTION_WORDS = frozenset("a an and are as at be been but by for from had has have he her him his i in into is it its of on or our she that the their them there these they this those to us was we were what when where which who whom whose will with you your".split())


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


class Graph:
    def __init__(self, rows):
        self.parent = {}
        for row in rows:
            a, b = nodes(row)
            self.parent.setdefault(a, a)
            self.parent.setdefault(b, b)
            self.join(a, b)

    def find(self, a):
        parent = self.parent
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def join(self, a, b):
        a, b = self.find(a), self.find(b)
        if a != b:
            self.parent[max(a, b)] = min(a, b)

    def component(self, row):
        return self.find(nodes(row)[0])


def nodes(row):
    return "en:" + en_family(row["en"]["word"]), "hi:" + hi_family(row["hi"]["word"])


def bucket(component):
    n = int(stable([SEED, component])[:8], 16) % 10
    return "train" if n < 8 else ("dev" if n == 8 else "test")


def stages(rows, graph):
    result = {}
    for split in ("train", "dev", "test"):
        raw = [r for r in rows if r["verse_split"] == split]
        eligible = [r for r in raw if bucket(graph.component(r)) == split]
        counts = collections.Counter(r["pair_id"] for r in eligible)
        supported = [r for r in eligible if split != "train" or counts[r["pair_id"]] >= 5]
        unique = {r["pair_id"]: r for r in sorted(supported, key=lambda r: stable([SEED, split, r["occurrence_id"]]))}
        pool = list(unique.values())[:128] if split != "train" else []
        hard = sum(any(q["pair_id"] != r["pair_id"] and q["en_pos_heuristic"] == r["en_pos_heuristic"] and q["frequency_bin"] == r["frequency_bin"] and graph.component(q) != graph.component(r) for q in unique.values()) for r in pool)
        result[split] = {"raw_links": len(raw), "raw_pair_types": len({r["pair_id"] for r in raw}), "family_verse_eligible_links": len(eligible), "family_verse_eligible_pair_types": len(counts), "supported_links": len(supported), "supported_pair_types": len(unique), "pool_pairs": len(pool), "hard_negative_candidates": hard}
    return result


def degree_table(rows):
    neighbors = collections.defaultdict(set)
    pair_counts = collections.Counter()
    ambiguity = collections.defaultdict(set)
    for row in rows:
        a, b = nodes(row)
        neighbors[a].add(b)
        neighbors[b].add(a)
        pair_counts[row["pair_id"]] += 1
        ambiguity[a].add(b)
    degrees = collections.Counter(len(v) for v in neighbors.values())
    return neighbors, pair_counts, ambiguity, {str(k): v for k, v in sorted(degrees.items())}


def check_frozen_identities(rows, graph, anchor):
    for split in ("train", "dev", "test"):
        eligible = [r for r in rows if r["verse_split"] == split and bucket(graph.component(r)) == split]
        if split == "train":
            support = collections.Counter(r["pair_id"] for r in eligible)
            actual = {r["occurrence_id"] for r in eligible if support[r["pair_id"]] >= 5}
            if actual != set(anchor["train_occurrence_ids"]) or len(actual) != len(anchor["train_occurrence_ids"]):
                raise ValueError("Frozen train occurrence identity mismatch")
            continue
        unique = {r["pair_id"]: r for r in sorted(eligible, key=lambda r: stable([SEED, split, r["occurrence_id"]]))}
        actual = []
        for r in list(unique.values())[:128]:
            negative = next((q["pair_id"] for q in unique.values() if q["pair_id"] != r["pair_id"] and q["en_pos_heuristic"] == r["en_pos_heuristic"] and q["frequency_bin"] == r["frequency_bin"] and graph.component(q) != graph.component(r)), None)
            actual.append((r["occurrence_id"], r["pair_id"], r["verse"], graph.component(r), negative))
        expected = [(p["occurrence_id"], p["pair_id"], p["verse"], p["family_id"], p["hard_negative_pair_id"]) for p in anchor[f"{split}_pool"]]
        if actual != expected:
            raise ValueError(f"Frozen {split} pool identity mismatch")


def boundaries(rows, full, view):
    """Count every original edge crossing view components; expose IDs for audit."""
    crossing = []
    for row in rows:
        a, b = nodes(row)
        ca = view.find(a) if a in view.parent else a
        cb = view.find(b) if b in view.parent else b
        if ca != cb:
            crossing.append({"pair_id": row["pair_id"], "occurrence_id": row["occurrence_id"], "en_node": a, "hi_node": b, "en_component": ca, "hi_component": cb, "original_component": full.component(row)})
    return crossing


def diagnose(rows, anchor):
    full = Graph(rows)
    neighbors, pair_counts, ambiguity, degrees = degree_table(rows)
    component_links = collections.Counter(full.component(r) for r in rows)
    component_nodes = collections.Counter(full.find(n) for n in full.parent)
    original = stages(rows, full)
    expected = {"train": (anchor["train_occurrences"], anchor["train_pair_types"]), "dev": (len(anchor["dev_pool"]), sum(x["hard_negative_pair_id"] is not None for x in anchor["dev_pool"])), "test": (len(anchor["test_pool"]), sum(x["hard_negative_pair_id"] is not None for x in anchor["test_pool"]))}
    observed = {"train": (original["train"]["supported_links"], original["train"]["supported_pair_types"]), "dev": (original["dev"]["pool_pairs"], original["dev"]["hard_negative_candidates"]), "test": (original["test"]["pool_pairs"], original["test"]["hard_negative_candidates"])}
    if observed != expected:
        raise ValueError(f"Frozen count mismatch: observed={observed}, expected={expected}")
    check_frozen_identities(rows, full, anchor)
    if sum(component_links.values()) != len(rows):
        raise AssertionError("Component accounting mismatch")
    views = {}
    crossings = {}
    selectors = {
        "high_degree_ge_5": lambda r: all(len(neighbors[n]) < 5 for n in nodes(r)),
        "english_function_connectors": lambda r: en_family(r["en"]["word"]) not in FUNCTION_WORDS,
        "low_support_ge_5": lambda r: pair_counts[r["pair_id"]] >= 5,
        "unambiguous_english": lambda r: len(ambiguity[nodes(r)[0]]) == 1,
        "combined": lambda r: all(len(neighbors[n]) < 5 for n in nodes(r)) and pair_counts[r["pair_id"]] >= 5 and len(ambiguity[nodes(r)[0]]) == 1,
    }
    for name, keep in selectors.items():
        retained = [r for r in rows if keep(r)]
        view = Graph(retained)
        crossing = boundaries(rows, full, view)
        original_split_sets = collections.defaultdict(set)
        for row in retained:
            original_split_sets[full.component(row)].add(bucket(view.component(row)))
        crossed_identities = {c: sorted(v) for c, v in original_split_sets.items() if len(v) > 1}
        # Original links never define new eligible rows. View-only stages are diagnostic.
        s = stages(retained, view)
        feasible = s["train"]["supported_pair_types"] >= 100 and all(s[k]["pool_pairs"] >= 64 and s[k]["hard_negative_candidates"] >= 64 for k in ("dev", "test"))
        views[name] = {"retained_links": len(retained), "retained_pair_types": len({r["pair_id"] for r in retained}), "components": len({view.find(n) for n in view.parent}), "stages": s, "original_cross_boundary_links": len(crossing), "original_cross_boundary_pair_types": len({x["pair_id"] for x in crossing}), "original_identity_cross_split_components": crossed_identities, "thresholds_met_in_view": feasible, "identity_safe_for_promotion": len(crossing) == 0 and not crossed_identities, "promotion_allowed": False}
        crossings[name] = crossing
    top = sorted(component_links.items(), key=lambda x: (-x[1], x[0]))[:20]
    summary = {"schema": "hi_full_null_diagnostic.v1", "label_status": "unlabelled pseudo-evidence; diagnostic only", "original": {"links": len(rows), "components": len(component_links), "component_link_size_histogram": dict(sorted(collections.Counter(component_links.values()).items())), "largest_components": [{"component": c, "links": n, "nodes": component_nodes[c]} for c, n in top], "lexeme_degree_histogram": degrees, "highest_degree_lexemes": [{"node": n, "degree": len(v)} for n, v in sorted(neighbors.items(), key=lambda x: (-len(x[1]), x[0]))[:30]], "stages": original, "frozen_contract_count_check": "PASS", "frozen_contract_identity_check": "PASS"}, "views": views}
    return summary, crossings, neighbors, pair_counts


def bridge_packet(rows, crossings):
    # Every proposed item is an actual original edge cut by a diagnostic view.
    packet, key = [], []
    by_occurrence = {r["occurrence_id"]: r for r in rows}
    selected = set()
    for cls, cut_edges in crossings.items():
        ordered = sorted(cut_edges, key=lambda x: stable([SEED, "bridge", cls, x["pair_id"], x["occurrence_id"]]))
        count = 0
        for edge in ordered:
            if edge["pair_id"] in selected:
                continue
            selected.add(edge["pair_id"])
            r = by_occurrence[edge["occurrence_id"]]
            item = stable([SEED, "bridge", r["occurrence_id"]])
            packet.append({"item_id": item, "en": r["en"]["word"], "hi": r["hi"]["word"], "judge_label": None})
            key.append({"item_id": item, "cut_view": cls, "pair_id": r["pair_id"], "occurrence_id": r["occurrence_id"], "verse": r["verse"]})
            count += 1
            if count == 12:
                break
    packet.sort(key=lambda x: x["item_id"])
    return {"status": "blinded, awaiting independent bilingual judgment", "items": packet}, {"items": key}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.resolve().is_relative_to(args.input_root.resolve()):
        raise ValueError("Diagnostic output cannot be inside frozen input root")
    before = {name: digest(args.input_root / name) for name in INPUT_NAMES}
    mining = json.loads((args.input_root / "mining_manifest.json").read_text())
    source = json.loads((args.input_root / "source_manifest.json").read_text())
    if mining["links_sha256"] != before["pseudo_links.json"] or mining["splits_sha256"] != before["splits.json"] or mining["source_manifest_sha256"] != before["source_manifest.json"] or source["splits_sha256"] != before["splits.json"]:
        raise ValueError("Frozen source hash mismatch")
    rows = json.loads((args.input_root / "pseudo_links.json").read_text())
    anchor = json.loads((args.input_root / "anchor_contract.json").read_text())
    if anchor["links_sha256"] != before["pseudo_links.json"] or anchor["splits_sha256"] != before["splits.json"]:
        raise ValueError("Frozen anchor hash mismatch")
    if len(rows) != mining["links"]:
        raise ValueError("Mining link count mismatch")
    summary, crossings, _, _ = diagnose(rows, anchor)
    packet, key = bridge_packet(rows, crossings)
    after = {name: digest(args.input_root / name) for name in INPUT_NAMES}
    if before != after:
        raise ValueError("Frozen input mutated during diagnosis")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    summary["input_sha256"] = before
    summary["post_input_sha256"] = after
    summary["input_mutation_check"] = "PASS"
    for name, obj in (("summary.json", summary), ("original_cross_boundary_edges.json", crossings), ("bridge_review_blind.json", packet), ("bridge_review_key.json", key)):
        (args.output_dir / name).write_text(json.dumps(obj, ensure_ascii=False, sort_keys=True, indent=2) + "\n")
    print(json.dumps({"component_count": summary["original"]["components"], "largest_links": summary["original"]["largest_components"][0]["links"], "frozen_count_check": "PASS", "input_mutation_check": "PASS", "output_dir": str(args.output_dir)}, sort_keys=True))


if __name__ == "__main__":
    main()
