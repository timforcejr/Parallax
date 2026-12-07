"""score the 'literally correct but feels different' sheets (examples_feel_{zh,hi}.csv), per the
pre-registration in examples_for_review/examples_manifest.md (thresholds/predictions fixed there).

Measure 1: LaBSE cosine(EN, translation), original space (examples_view.labse_cosines). Compared with the 10 Good and
10 Bad rows of examples_en_{pair}.csv and the random-pair baseline p95 (outputs/eval/examples_baseline_{pair}.json).
Measure 2: neighbourhood distance = 1 - cos(unit mean content-word vector EN, same for translation) in the aligned
300-d space, exactly the examples_view sentence marker; Euclidean distance of the two unit markers also stored.
Descriptive only (n=5/pair); LLM-written rows, reviewed by native speakers. CPU only.
  nice -n 19 $NLP_PYTHON src/examples_feel.py
Site copies:
  feel_{pair}.json      = scored doc + each row's display text (Fable reads this; Current/Astra ignore the extra keys)
  feel_text_{pair}.json = display text only, no scores (Astra reads this)
  $NLP_PYTHON src/examples_feel.py --site-only --site demo/designs/fable/examples_view   # both files from outputs/eval
  $NLP_PYTHON src/examples_feel.py --site-text-only --site demo/designs/astra/examples_view   # feel_text only
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402
import examples_view as ev  # noqa: E402

FEEL_CSV = {"zh": "examples_feel_zh.csv", "hi": "examples_feel_hi.csv"}


def read_feel(pair, root=REPO_ROOT):
    p = Path(root) / ev.SRC_DIR / FEEL_CSV[pair]
    with open(p, encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


def side(x, ref):
    return "above" if x > ref else ("below" if x < ref else "equal")


def range_summary(vals):
    v = np.asarray(vals, dtype=np.float64)
    return dict(min=float(v.min()), median=float(np.median(v)), max=float(v.max()), n=int(v.size))


def position(x, good, bad, higher_is_more_similar):
    """Where x falls relative to Good/Bad value lists (descriptive)."""
    g, b = np.asarray(good), np.asarray(bad)
    return dict(side_of_good_median=side(x, float(np.median(g))),
                in_good_range=bool(g.min() <= x <= g.max()),
                n_good_above=int((g > x).sum()), n_bad_above=int((b > x).sum()),
                below_good_min=bool(x < g.min()), above_good_max=bool(x > g.max()))


def marker_distances(rows, lang, sp_en, sp_l):
    """id -> dict(dist_cos, dist_euclid, n_cw_en, n_cw_tr); None dists if a side has no content word."""
    out = {}
    for r in rows:
        ce = ev.content_words(r["english"], "en", sp_en)
        ct = ev.content_words(r["translation"], lang, sp_l)
        if ce and ct:
            me, mt = ev.unit(sp_en.X[ce].mean(0)), ev.unit(sp_l.X[ct].mean(0))
            d = dict(dist_cos=float(1.0 - me @ mt), dist_euclid=float(np.linalg.norm(me - mt)))
        else:
            d = dict(dist_cos=None, dist_euclid=None)
        out[r["id"]] = dict(d, n_cw_en=len(ce), n_cw_tr=len(ct))
    return out


def run_pair(pair, out_dir, root=REPO_ROOT):
    ref_rows = ev.read_rows(pair, root)
    feel = read_feel(pair, root)
    allrows = ref_rows + feel
    cos = ev.labse_cosines(allrows)
    sp_en, sp_l, pins = ev.load_spaces(pair, root)
    md = marker_distances(allrows, pair, sp_en, sp_l)
    base = json.loads((Path(root) / "outputs/eval" / f"examples_baseline_{pair}.json").read_text())["baseline"]
    gid = [r["id"] for r in ref_rows if r["label_intended"] == "good"]
    bid = [r["id"] for r in ref_rows if r["label_intended"] == "bad"]
    gc, bc = [cos[i] for i in gid], [cos[i] for i in bid]
    gd = [md[i]["dist_cos"] for i in gid if md[i]["dist_cos"] is not None]
    bd = [md[i]["dist_cos"] for i in bid if md[i]["dist_cos"] is not None]
    rows = []
    for r in feel:
        i = r["id"]
        d = md[i]["dist_cos"]
        rows.append(dict(id=i, difference_type=r["difference_type"], unsure="unsure" in r.get("note_en", "").lower(),
                         cosine=round(cos[i], 6), above_baseline_p95=cos[i] > base["p95"],
                         cosine_position=position(cos[i], gc, bc, True),
                         marker_dist_cos=None if d is None else round(d, 6),
                         marker_dist_euclid=None if d is None else round(md[i]["dist_euclid"], 6),
                         n_content_words=[md[i]["n_cw_en"], md[i]["n_cw_tr"]],
                         dist_position=None if d is None else position(d, gd, bd, False)))
    fc = [x["cosine"] for x in rows]
    med = float(np.median(gc))
    doc = dict(pair=pair, label=ev.LABEL, preregistration="examples manifest (fixed before scoring; not included)",
               prediction="LaBSE cosine does NOT separate feels-different rows from Good: in/near Good range, above baseline p95",
               baseline_p95=base["p95"],
               good_cosine=range_summary(gc), bad_cosine=range_summary(bc),
               good_marker_dist_cos=range_summary(gd), bad_marker_dist_cos=range_summary(bd),
               feel_cosine=range_summary(fc),
               n_feel_in_good_range=sum(1 for x in rows if x["cosine_position"]["in_good_range"]),
               n_feel_below_good_median=sum(1 for x in rows if x["cosine_position"]["side_of_good_median"] == "below"),
               n_feel_above_baseline_p95=sum(1 for x in rows if x["above_baseline_p95"]),
               n_feel_below_good_min=sum(1 for x in rows if x["cosine_position"]["below_good_min"]),
               good_median_cosine=med, rows=rows,
               distance_definition="1 - cosine of unit mean content-word vectors (EN vs translation) in aligned 300-d space")
    out = Path(out_dir) / f"examples_feel_{pair}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    inputs = {ev.SRC_DIR + "/" + n: ev.sha256_file(Path(root) / ev.SRC_DIR / n) for n in (FEEL_CSV[pair], ev.CSV_NAME[pair])}
    inputs.update(pins)
    inputs[f"outputs/eval/examples_baseline_{pair}.json"] = ev.sha256_file(Path(root) / "outputs/eval" / f"examples_baseline_{pair}.json")
    sc = ev.build_sidecar(out.name, inputs, dict(script="src/examples_feel.py"))
    sc["script"] = "src/examples_feel.py"
    Path(str(out) + ".provenance.json").write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
    return out, doc


SITE_TEXT = ("english", "translation", "romanization", "note_en")          # joined onto the scored rows (Fable)
SITE_TEXT_KEYS = ("id", "english", "translation", "romanization", "difference_type", "note_en")   # feel_text rows (Astra)


def site_doc(doc, feel_rows):
    """The scored doc plus each row's display text from the feel CSV (joined on id); scores untouched. the label is the
    current ev.LABEL (the scored eval JSON keeps the label it was scored under)."""
    by = {r["id"]: _display(r) for r in feel_rows}
    return dict(doc, label=ev.LABEL, rows=[dict(r, **{k: by[r["id"]].get(k, "") for k in SITE_TEXT}) for r in doc["rows"]])


def _display(row):
    """the row with its rendered reading note via ev.display_note (no 'unsure' hedge); the raw CSV is untouched."""
    return dict(row, note_en=ev.display_note(row.get("note_en", "")))


def site_text(pair, root=REPO_ROOT):
    """The display text of the feel rows (no model, no scores; scores stay in feel_{pair}.json)."""
    name = FEEL_CSV[pair]
    return dict(pair=pair, label=ev.LABEL, source=ev.SRC_DIR + "/" + name,
                source_sha256=ev.sha256_file(Path(root) / ev.SRC_DIR / name),
                rows=[{k: r[k] for k in SITE_TEXT_KEYS} for r in map(_display, read_feel(pair, root))])


def write_site(pair, scored_path, site_dir, root=REPO_ROOT):
    """feel_{pair}.json (scores + text) from the scored JSON."""
    doc = json.loads(Path(scored_path).read_text(encoding="utf-8"))
    dst = Path(site_dir) / f"feel_{pair}.json"
    dst.write_text(json.dumps(site_doc(doc, read_feel(pair, root)), ensure_ascii=False, sort_keys=True, indent=1), encoding="utf-8")
    return dst


def write_site_text(pair, site_dir, root=REPO_ROOT):
    dst = Path(site_dir) / f"feel_text_{pair}.json"
    dst.write_text(json.dumps(site_text(pair, root), ensure_ascii=False, sort_keys=True, indent=1) + "\n", encoding="utf-8")
    return dst


def build_feel3d_doc(pair, feel, cos, sp_en, sp_l):
    """the ranked pairs' JSON schema for the feel rows only (frame = these rows' content words; same
    layouts/seeds as examples_view). cos = id -> scored LaBSE cosine (copied, never recomputed)."""
    pts, X, per_ex = ev.build_points(feel, pair, sp_en, sp_l)
    doc = ev.build_pair_json(pair, feel, cos, pts, X, per_ex, ev.compute_layouts(X))
    doc.pop("contributed", None)
    doc["ranking_rule"] = "none: the 5 feel pairs are pre-registered (examples_manifest.md); scores in feel_%s.json" % pair
    doc["ranking"] = dict(good5=[], bad5=[], median_good_cosine=None, n_bad_above_median_good=None, n_bad=0,
                          n_good=0, mean_good_cosine=None, mean_bad_cosine=None)
    for e in doc["examples"]:
        e["selected"] = "feel"
    doc["points_frame"] = "feel3d: content words of the 5 feel pairs only"
    return doc


def run_feel3d(pair, out_dir, site_dir, root=REPO_ROOT):
    feel = read_feel(pair, root)
    scored = json.loads((Path(root) / "outputs/eval" / f"examples_feel_{pair}.json").read_text(encoding="utf-8"))
    cos = {r["id"]: r["cosine"] for r in scored["rows"]}
    sp_en, sp_l, pins = ev.load_spaces(pair, root)
    doc = build_feel3d_doc(pair, feel, cos, sp_en, sp_l)
    txt = json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    name = f"feel3d_{pair}.json"
    outs = [Path(out_dir) / f"examples_feel3d_{pair}.json", Path(site_dir) / name]
    csv_path = Path(root) / ev.SRC_DIR / FEEL_CSV[pair]
    inputs = {ev.SRC_DIR + "/" + FEEL_CSV[pair]: ev.sha256_file(csv_path),
              f"outputs/eval/examples_feel_{pair}.json": ev.sha256_file(Path(root) / "outputs/eval" / f"examples_feel_{pair}.json")}
    inputs.update(pins)
    for o in outs:
        o.parent.mkdir(parents=True, exist_ok=True)
        o.write_text(txt, encoding="utf-8")
    sc = ev.build_sidecar(outs[0].name, inputs, dict(n_points=len(doc["points"]),
                          command="nice -n 19 $NLP_PYTHON src/examples_feel.py --feel3d"))
    sc["script"] = "src/examples_feel.py"
    sc["code_sha256"] = {f: ev.sha256_file(Path(root) / "src" / f) for f in ("examples_feel.py", "examples_view.py")}
    Path(str(outs[0]) + ".provenance.json").write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
    return outs[1], doc


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "outputs/eval"))
    ap.add_argument("--site", default=str(REPO_ROOT / "demo/site/examples_view"))
    ap.add_argument("--site-only", action="store_true", help="no model: write feel_{pair}.json and feel_text_{pair}.json from the scored JSON")
    ap.add_argument("--site-text-only", action="store_true", help="no model: write feel_text_{pair}.json only")
    ap.add_argument("--feel3d", action="store_true", help="feel3d_{pair}.json (4 layouts per feel pair); no LaBSE")
    a = ap.parse_args(argv)
    if a.feel3d:
        for p in ("zh", "hi"):
            o, d = run_feel3d(p, a.out, a.site)
            print("wrote", o, "points", len(d["points"]))
        return
    if a.site_only or a.site_text_only:
        for p in ("zh", "hi"):
            if a.site_only: print("wrote", write_site(p, Path(a.out) / f"examples_feel_{p}.json", a.site))
            print("wrote", write_site_text(p, a.site))
        return
    for p in ("zh", "hi"):
        out, doc = run_pair(p, a.out)
        write_site(p, out, a.site)
        write_site_text(p, a.site)
        print(p, "good", doc["good_cosine"], "feel", doc["feel_cosine"], "p95", doc["baseline_p95"])
        for r in doc["rows"]:
            print(" ", r["id"], r["difference_type"], "unsure" if r["unsure"] else "", f"cos={r['cosine']:.3f}",
                  r["cosine_position"]["side_of_good_median"], "dist=", r["marker_dist_cos"], r["dist_position"] and r["dist_position"]["side_of_good_median"])


if __name__ == "__main__":
    main()
