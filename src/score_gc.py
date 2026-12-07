"""G-C1/G-C2 scorer. Rule fixed before any judgment exists.

Reads judged copies of the frozen sheets, checks frozen sha + row ids/text, fails loud on
blank/invalid judgments. Rules (question nlp-p21-gc-scoring-rule-20261027; rule A signed
and binding):
  A (gating, default): strict (partial = not correct); gate stat = mean of judges' precisions.
  B: lenient (partial = correct); mean of judges.   C: strict; gate stat = min over judges.
G-C1 bar 0.90 over all 100 pairs; G-C2 bar 0.80 over the 164 content links only; function
links reported (gating=False). One judge -> that judge's value, labelled single-judge.
Writes outputs/eval/gc_scores.csv + .provenance.json. CPU only.
"""
from __future__ import annotations

import argparse, csv, datetime, subprocess, hashlib, itertools, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_QUIXOTE, OUTPUTS_EVAL, REPO_ROOT  # noqa: E402

REVIEW = DATA_QUIXOTE / "review"
SHEETS = {
    "G-C1": ("gc1_sentence_sample", 100, "13c3e2840eeead2ed3f15cf2d82a4ade6b9d945d6d88958e6b8e4d90ae9e0e70"),
    "G-C2": ("gc2_word_sample", 300, "f30d6729e4f33a7358eda71dbb6eafadddfeb6cec60362e0609e00bc9032d59a"),
}
BARS = {"G-C1": 0.90, "G-C2": 0.80}
VALID = {"correct", "partial", "wrong"}
RULES = ("A", "B", "C")
QUESTION_ID = "nlp-p21-gc-scoring-rule-20261027"
FIELDS = ["gate", "rule", "judge", "subset", "n", "correct", "partial", "wrong",
          "precision", "bar", "pass", "gating", "label"]


class ScoreError(Exception):
    pass


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p: Path) -> list[dict]:
    with open(p, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def load_judged(gate: str, judged: Path, review: Path, check_sha: bool = True) -> list[dict]:
    stem, n_expected, sha = SHEETS[gate]
    frozen_p = review / f"{stem}.csv"
    if check_sha and sha256(frozen_p) != sha:
        raise ScoreError(f"{gate}: frozen sheet sha mismatch ({frozen_p})")
    frozen, rows = read(frozen_p), read(judged)
    if len(frozen) != n_expected and check_sha:
        raise ScoreError(f"{gate}: frozen row count {len(frozen)} != {n_expected}")
    if [r["id"] for r in rows] != [r["id"] for r in frozen]:
        raise ScoreError(f"{gate}: {judged.name} row ids/order differ from frozen sheet")
    skip = {"judgment", "notes"}
    for fr, jr in zip(frozen, rows):
        for k in fr:
            if k not in skip and fr[k] != jr.get(k):
                raise ScoreError(f"{gate}: {judged.name} row {fr['id']} altered column {k}")
    for r in rows:
        v = (r.get("judgment") or "").strip().lower()
        if v not in VALID:
            raise ScoreError(f"{gate}: {judged.name} row {r['id']} invalid/blank judgment {r.get('judgment')!r}")
        r["judgment"] = v
    return rows


def counts(rows: list[dict]) -> dict:
    c = {k: sum(r["judgment"] == k for r in rows) for k in VALID}
    c["n"] = len(rows)
    return c


def prec(c: dict, lenient: bool) -> float:
    return (c["correct"] + (c["partial"] if lenient else 0)) / c["n"]


def kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in VALID)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)


def score(judged: dict[str, dict[str, list[dict]]], in_force: str = "A") -> tuple[list[dict], dict]:
    """judged[gate][judge] -> rows. Returns (csv rows, kappas)."""
    out, kap = [], {}
    for gate, byj in judged.items():
        judges = sorted(byj)
        subsets = {"all": lambda r: True} if gate == "G-C1" else {
            "content": lambda r: r["stratum"].startswith("content"),
            "function": lambda r: r["stratum"].startswith("function")}
        for sub, f in subsets.items():
            per = {j: counts([r for r in byj[j] if f(r)]) for j in judges}
            for rule in RULES:
                lenient = rule == "B"
                ps = [prec(per[j], lenient) for j in judges]
                for j in judges:
                    out.append(_row(gate, rule, j, sub, per[j], prec(per[j], lenient), None, False, ""))
                stat = min(ps) if rule == "C" else sum(ps) / len(ps)
                tot = {k: sum(per[j][k] for j in judges) for k in ("n", *VALID)}
                label = ("single-judge " if len(judges) == 1 else "") + {
                    "A": "mean strict", "B": "mean lenient", "C": "min strict"}[rule]
                gating = rule == in_force and sub != "function"
                out.append(_row(gate, rule, "gate", sub, tot, stat, BARS[gate] if sub != "function" else None,
                                gating, label))
        if len(judges) >= 2:
            for a, b in itertools.combinations(judges, 2):
                kap[f"{gate}:{a}-{b}"] = kappa([r["judgment"] for r in byj[a]], [r["judgment"] for r in byj[b]])
    return out, kap


def _row(gate, rule, judge, sub, c, p, bar, gating, label):
    return {"gate": gate, "rule": rule, "judge": judge, "subset": sub, "n": c["n"], "correct": c["correct"],
            "partial": c["partial"], "wrong": c["wrong"], "precision": f"{p:.4f}",
            "bar": "" if bar is None else bar, "pass": "" if bar is None else str(p >= bar),
            "gating": gating, "label": label}


def find_returns(gate: str, dirs: list[Path]) -> dict[str, Path]:
    stem = SHEETS[gate][0]
    found = {}
    for d in dirs:
        for p in sorted(d.glob(f"{stem}_judged_*.csv")):
            found.setdefault(p.stem.split("_judged_", 1)[1], p)
    return found


def _git() -> dict:
    def g(*c):
        return subprocess.run(["git", "-C", str(REPO_ROOT), *c], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"git_hash": g("rev-parse", "HEAD"), "git_dirty": bool(g("status", "--porcelain"))}
    except Exception:  # noqa: BLE001
        return {"git_hash": None, "git_dirty": None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--review", type=Path, default=REVIEW)
    ap.add_argument("--returns", type=Path, nargs="*", default=None)
    ap.add_argument("--out", type=Path, default=OUTPUTS_EVAL / "gc_scores.csv")
    ap.add_argument("--rule", default="A", choices=RULES, help="rule in force (A signed, binding)")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing existing scores + sidecar")
    ap.add_argument("--no-sha-check", action="store_true", help="toy tests only")
    a = ap.parse_args(argv)
    dirs = a.returns or [a.review / "returns", a.review]
    try:
        judged, files = {}, {}
        for gate in SHEETS:
            found = find_returns(gate, dirs)
            if not found:
                raise ScoreError(f"{gate}: no judged returns found in {[str(d) for d in dirs]}")
            files[gate] = {j: {"path": str(p), "sha256": sha256(p)} for j, p in found.items()}
            judged[gate] = {j: load_judged(gate, p, a.review, not a.no_sha_check) for j, p in found.items()}
    except ScoreError as e:
        print(f"FAIL (no score written): {e}", file=sys.stderr)
        return 2
    prov_path = a.out.with_suffix(".provenance.json")
    if (a.out.exists() or prov_path.exists()) and not a.overwrite:
        print(f"FAIL (no score written): {a.out} or its sidecar exists; pass --overwrite", file=sys.stderr)
        return 3
    rows, kap = score(judged, a.rule)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    prov = {"script": "src/score_gc.py", "rule_in_force": a.rule, "scoring_question": QUESTION_ID,
            "note": "rule A binding per signed answer; B=lenient mean, C=strict min-of-judges",
            "judges": {g: sorted(j) for g, j in judged.items()}, "kappa": kap,
            "low_agreement_caveat": any(k < 0.4 for k in kap.values()),
            "frozen_sha256": {g: SHEETS[g][2] for g in SHEETS}, "csv_sha256": sha256(a.out),
            "interpreter": {"executable": sys.executable, "python_version": sys.version.split()[0]},
            "judged_files": files, "argv": list(sys.argv if argv is None else argv),
            "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            **_git()}
    prov_path.write_text(json.dumps(prov, indent=2))
    for r in rows:
        if r["judge"] == "gate" and r["rule"] == a.rule and r["bar"] != "":
            print(f"{r['gate']} {r['subset']} rule {a.rule} {r['label']}: {r['precision']} (bar {r['bar']}) pass={r['pass']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
