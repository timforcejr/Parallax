"""— compute the G-E6 verdict on T-M from an already-written
outputs/eval/align_crosslingual_tm.csv + .provenance.json (src/align.py crosslingual
--std-train/--std-test T-M), and append it to the sidecar's extra.gE6_tm block. Does
not re-fit or re-score anything; read-only w.r.t. the CSV.

    python -u src/ge6_tm_verdict.py outputs/eval/align_crosslingual_tm.csv
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402

THRESHOLD = 0.70


def main() -> None:
    csv_path = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        REPO_ROOT / "outputs" / "eval" / "align_crosslingual_tm.csv"
    if not csv_path.is_absolute():
        csv_path = REPO_ROOT / csv_path
    rows = list(csv.DictReader(csv_path.open()))
    by_tgt = {r["tgt_cell"]: float(r["p1_csls"]) for r in rows}
    n_test = {r["tgt_cell"]: int(r["n_test_words"]) for r in rows}
    assert len(set(n_test.values())) == 1, f"n_test not identical across targets: {n_test}"
    enmod_csls = by_tgt["enmod"]
    ratios = {t: round(by_tgt[t] / enmod_csls, 4) for t in ("en1600", "en1885")}
    verdict = "MET" if all(r >= THRESHOLD for r in ratios.values()) else "FAIL"

    side_path = csv_path.with_suffix(".provenance.json")
    side = json.loads(side_path.read_text())
    side["extra"]["gE6_tm"] = dict(
        rule="G-E6 (re-registered 2026-09-26): each historical CSLS P@1 >= 0.70 * "
             "ESmod->ENmod CSLS P@1, all measured on the shared T-M test.",
        threshold=THRESHOLD,
        csls_p1=by_tgt, n_test_words=n_test["enmod"], ratios_vs_enmod=ratios,
        verdict=verdict,
        original_superseded_test_outcome=dict(
            note="per-target modern-MUSE freq_split test (different test words per "
                 "target), never deleted -- outputs/eval/align_crosslingual.csv",
            en1885_csls=0.441, en1600_csls=0.229, enmod_csls=0.803,
            ratios=dict(en1885=0.55, en1600=0.29), verdict="FAIL"),
    )
    side_path.write_text(json.dumps(side, indent=2, default=float))
    print(f"[gE6_tm] csls enmod={enmod_csls} en1885={by_tgt['en1885']} "
          f"en1600={by_tgt['en1600']} ratios={ratios} verdict={verdict}", flush=True)
    print(f"[gE6_tm] updated {side_path}", flush=True)


if __name__ == "__main__":
    main()
