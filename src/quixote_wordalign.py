"""word alignment inside the aligned Quixote sentence pairs.

Primary aligner: eflomal (statistical IBM1+HMM+fertility, forward+reverse,
grow-diag-final-and symmetrisation) -- independent of any measuring encoder.
Secondary aligner: SimAlign (XLM-R-base, itermax) -- reported separately,
flagged circular.

Stages
  tokenize  -- word-level tokens + char offsets for every non-(0-1/1-0) pair
               in data/quixote/sent_align/*.tsv (II_045 excluded, see NOTE).
  eflomal   -- global fwd+rev eflomal run, GDFA symmetrisation, per-chapter
               link files.
  simalign  -- XLM-R-base itermax secondary run, per-chapter link files.
  sample    -- freeze the 300-link G-C2 review sheet (TEST chapters, not
               II_045; stratified content/function x frequency band).
  all       -- tokenize -> eflomal -> simalign -> sample

NOTE (II_045 exclusion): flagged chapter II_045 as having two episodes
in the opposite order between pg2000 (Cervantes) and Ormsby (18 deletions,
some wrong sentence pairs) -- a confound for word alignment, which assumes
its input sentence pairs are genuine translations. Per If-confound
handling this chapter is excluded from word linking and from the G-C2 sample;
its sentence pairs remain in data/quixote/sent_align/ untouched.

Content-word links: every linkable (non-0-1/0-1) token pair produces a link;
each link is tagged content/function (small curated stopword lists) so
can filter to content words downstream, and G-C2 can stratify across
both -- "content-word links only" is applied as a
*downstream* filter, not at alignment time (function words help constrain
the aligner and are needed for the G-C2 stratification the directive asks
for).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_QUIXOTE, REPO_ROOT, ensure_dir  # noqa: E402
from quixote_align import read_chapter_tsv, sha256_file  # noqa: E402

SENT_DIR = DATA_QUIXOTE / "sent_align"
SENT_MANIFEST = SENT_DIR / "manifest.json"
OUT_DIR = DATA_QUIXOTE / "word_align"
REVIEW_DIR = DATA_QUIXOTE / "review"
GC2_CSV = REVIEW_DIR / "gc2_word_sample.csv"
GC2_README = REVIEW_DIR / "gc2_word_sample_README.md"
MANIFEST_PATH = OUT_DIR / "manifest.json"

EXCLUDE_CHAPTERS = {"II_045"}  # confound: reordered episodes vs Ormsby
SEED = 20260927
SAMPLE_N = 300

WORD_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿ]+(?:['’][A-Za-zÀ-ÖØ-öø-ÿ]+)*")

# Small curated function-word lists (closed classes) for content/function
# tagging only -- diagnostic/stratification, not a POS tagger.
STOP_ES = set("""
el la los las un una unos unas de del al a ante bajo cabe con contra desde
en entre hacia hasta para por segun sin so sobre tras y e ni o u pero mas
sino que si aunque como cuando porque pues ya bien tan tanto tal cual quien
quienes cuyo cuya se le les lo la los las me te nos os mi mis tu tus su sus
nuestro nuestra nuestros nuestras vuestro vuestra este esta estos estas ese
esa esos esas aquel aquella aquellos aquellas yo tu el ella ello nosotros
nosotras vosotros vosotras ellos ellas usted ustedes es son fue fueron era
eran ha han he has hemos habeis habia habian sera seran soy eres somos sois
no muy mas menos donde adonde
""".split())

STOP_EN = set("""
the a an of to in on at by for with without from into onto upon over under
between among through during before after above below and or nor but so
yet as if when while because although though than that which who whom
whose this these that those i you he she it we they me him her us them my
your his its our their mine yours hers ours theirs is are was were be been
being have has had do does did not no more most so such very own same
""".split())


def is_content(tok: str, lang: str) -> bool:
    stop = STOP_ES if lang == "es" else STOP_EN
    return tok.lower() not in stop and len(tok) > 1


def tokenize(text: str) -> list[dict]:
    """Word tokens with char offsets; keeps original casing, lower stored too."""
    out = []
    for m in WORD_RE.finditer(text):
        out.append({"text": m.group(0), "lower": m.group(0).lower(),
                    "start": m.start(), "end": m.end()})
    return out


def load_sent_manifest() -> dict:
    return json.loads(SENT_MANIFEST.read_text(encoding="utf-8"))


def iter_pairs(chapters: list[dict]):
    """Yield (chapter_key, split, row_idx, row) for every linkable pair."""
    for ch in chapters:
        key = ch["key"]
        if key in EXCLUDE_CHAPTERS:
            continue
        rows = read_chapter_tsv(SENT_DIR / f"{key}.tsv")
        for i, row in enumerate(rows):
            if not row["es_ids"] or not row["en_ids"]:
                continue  # 0-1 / 1-0 deletion, skip per directive
            yield key, ch["split"], i, row


# --------------------------------------------------------------------------
# stage: tokenize
# --------------------------------------------------------------------------

def stage_tokenize(threads: int) -> dict:
    man = load_sent_manifest()
    chapters = man["chapters"]
    tok_dir = ensure_dir(OUT_DIR / "tokens")
    n_pairs = 0
    n_excluded_chapters = 0
    for ch in chapters:
        if ch["key"] in EXCLUDE_CHAPTERS:
            n_excluded_chapters += 1
    recs_by_chapter: dict[str, list[dict]] = defaultdict(list)
    for key, split, i, row in iter_pairs(chapters):
        es_tok = tokenize(row["es_text"])
        en_tok = tokenize(row["en_text"])
        recs_by_chapter[key].append({
            "row": i, "split": split,
            "es_ids": row["es_ids"], "en_ids": row["en_ids"],
            "es_text": row["es_text"], "en_text": row["en_text"],
            "es_tok": es_tok, "en_tok": en_tok,
        })
        n_pairs += 1
    for key, recs in recs_by_chapter.items():
        (tok_dir / f"{key}.json").write_text(
            json.dumps(recs, ensure_ascii=False), encoding="utf-8")
    print(f"tokenize: {n_pairs} pairs across {len(recs_by_chapter)} chapters "
          f"({n_excluded_chapters} excluded: {sorted(EXCLUDE_CHAPTERS)})")
    return {"n_pairs": n_pairs, "n_chapters": len(recs_by_chapter),
            "excluded_chapters": sorted(EXCLUDE_CHAPTERS)}


def load_tokenized():
    tok_dir = OUT_DIR / "tokens"
    chapters = {}
    for p in sorted(tok_dir.glob("*.json")):
        chapters[p.stem] = json.loads(p.read_text(encoding="utf-8"))
    return chapters


# --------------------------------------------------------------------------
# stage: eflomal (primary)
# --------------------------------------------------------------------------

def grow_diag_final_and(fwd: set, rev: set, n_src: int, n_trg: int) -> set:
    """Och & Ney (2003) grow-diag-final-and symmetrisation.

    Chosen over plain intersection: intersection alone drops most content
    words in these long, heavily-reordered literary sentences (Spanish free
    word order vs Ormsby's English), starving the downstream link count;
    GDFA recovers those via neighbour growth while still requiring both
    directions to agree at the seed, which keeps precision high (standard
    choice in Moses/fast_align pipelines, Koehn 2005).
    """
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1),
                 (-1, -1), (-1, 1), (1, -1), (1, 1)]
    inter = fwd & rev
    union = fwd | rev
    align = set(inter)
    src_aligned = {i for i, j in align}
    trg_aligned = {j for i, j in align}

    def grow_diag():
        added = True
        while added:
            added = False
            for i, j in list(align):
                for di, dj in neighbors:
                    ni, nj = i + di, j + dj
                    if not (0 <= ni < n_src and 0 <= nj < n_trg):
                        continue
                    if (ni, nj) in align:
                        continue
                    if (ni not in src_aligned or nj not in trg_aligned) and (ni, nj) in union:
                        align.add((ni, nj))
                        src_aligned.add(ni)
                        trg_aligned.add(nj)
                        added = True

    grow_diag()
    for half in (fwd, rev):
        for i, j in half:
            if i not in src_aligned and j not in trg_aligned:
                align.add((i, j))
                src_aligned.add(i)
                trg_aligned.add(j)
    return align


def parse_pharaoh(line: str) -> set:
    line = line.strip()
    if not line:
        return set()
    out = set()
    for tok in line.split():
        i, j = tok.split("-")
        out.add((int(i), int(j)))
    return out


def stage_eflomal(threads: int) -> dict:
    import eflomal

    chapters = load_tokenized()
    order = []  # (chapter_key, rec_idx)
    src_lines, trg_lines = [], []
    for key, recs in chapters.items():
        for ridx, rec in enumerate(recs):
            order.append((key, ridx))
            src_lines.append(" ".join(t["lower"] for t in rec["es_tok"]) + "\n")
            trg_lines.append(" ".join(t["lower"] for t in rec["en_tok"]) + "\n")

    fwd_path = OUT_DIR / "_eflomal_fwd.align"
    rev_path = OUT_DIR / "_eflomal_rev.align"
    t0 = time.time()
    aligner = eflomal.Aligner(model=3, n_samplers=3)
    aligner.align(src_lines, trg_lines,
                  links_filename_fwd=str(fwd_path),
                  links_filename_rev=str(rev_path),
                  quiet=True)
    dt = time.time() - t0

    fwd_lines = fwd_path.read_text(encoding="utf-8").splitlines()
    rev_lines = rev_path.read_text(encoding="utf-8").splitlines()
    assert len(fwd_lines) == len(order) == len(rev_lines), \
        (len(fwd_lines), len(order), len(rev_lines))

    per_chapter_links = defaultdict(dict)
    n_links = 0
    for (key, ridx), fl, rl in zip(order, fwd_lines, rev_lines):
        rec = chapters[key][ridx]
        n_src, n_trg = len(rec["es_tok"]), len(rec["en_tok"])
        fwd = parse_pharaoh(fl)
        rev = parse_pharaoh(rl)  # eflomal writes both fwd and rev already as src_idx-trg_idx
        sym = grow_diag_final_and(fwd, rev, n_src, n_trg)
        per_chapter_links[key][ridx] = sorted(sym)
        n_links += len(sym)

    for key, links_by_row in per_chapter_links.items():
        out = []
        for ridx, links in sorted(links_by_row.items()):
            out.append({"row": ridx, "links": links})
        (OUT_DIR / f"{key}.eflomal.json").write_text(
            json.dumps(out), encoding="utf-8")

    fwd_path.unlink(missing_ok=True)
    rev_path.unlink(missing_ok=True)
    print(f"eflomal: {n_links} links across {len(order)} pairs in {dt:.1f}s "
          f"(model=3 IBM1+HMM+fertility, GDFA symmetrisation)")
    return {"n_pairs": len(order), "n_links": n_links, "seconds": dt,
            "model": 3, "symmetrization": "grow-diag-final-and"}


# --------------------------------------------------------------------------
# stage: simalign
# --------------------------------------------------------------------------

def stage_simalign(threads: int, time_budget_s: float = 3600.0) -> dict:
    import torch
    torch.set_num_threads(threads)
    from simalign import SentenceAligner

    chapters = load_tokenized()
    order = []
    for key, recs in chapters.items():
        for ridx in range(len(recs)):
            order.append((key, ridx))

    aligner = SentenceAligner(model="xlmr", token_type="bpe",
                               matching_methods="i", device="cpu", layer=8)

    t0 = time.time()
    per_chapter_links = defaultdict(dict)
    n_links = 0
    n_done = 0
    timed_out = False
    for key, recs in chapters.items():
        links_by_row = {}
        for ridx, rec in enumerate(recs):
            es_words = [t["lower"] for t in rec["es_tok"]]
            en_words = [t["lower"] for t in rec["en_tok"]]
            if not es_words or not en_words:
                links_by_row[ridx] = []
                continue
            aligns = aligner.get_word_aligns(es_words, en_words)
            links = sorted(set(aligns.get("itermax", [])))
            links_by_row[ridx] = links
            n_links += len(links)
            n_done += 1
            if time.time() - t0 > time_budget_s:
                timed_out = True
                break
        per_chapter_links[key] = links_by_row
        (OUT_DIR / f"{key}.simalign.json").write_text(
            json.dumps([{"row": r, "links": l} for r, l in sorted(links_by_row.items())]),
            encoding="utf-8")
        if timed_out:
            break
    dt = time.time() - t0
    print(f"simalign: {n_links} links across {n_done}/{len(order)} pairs in {dt:.1f}s"
          f"{' (TIMED OUT, budget ' + str(time_budget_s) + 's)' if timed_out else ''}")
    return {"n_pairs_done": n_done, "n_pairs_total": len(order), "n_links": n_links,
            "seconds": dt, "model": "xlm-roberta-base", "layer": 8,
            "matching_method": "itermax", "timed_out": timed_out}


# --------------------------------------------------------------------------
# agreement between eflomal (GDFA) and simalign (itermax)
# --------------------------------------------------------------------------

def compute_agreement() -> dict:
    chapters = load_tokenized()
    n_ef, n_sa, n_both, n_union = 0, 0, 0, 0
    for key in chapters:
        ef_p = OUT_DIR / f"{key}.eflomal.json"
        sa_p = OUT_DIR / f"{key}.simalign.json"
        if not (ef_p.exists() and sa_p.exists()):
            continue
        ef = {d["row"]: set(map(tuple, d["links"])) for d in json.loads(ef_p.read_text())}
        sa = {d["row"]: set(map(tuple, d["links"])) for d in json.loads(sa_p.read_text())}
        for row in ef:
            if row not in sa:
                continue
            e, s = ef[row], sa[row]
            n_ef += len(e)
            n_sa += len(s)
            n_both += len(e & s)
            n_union += len(e | s)
    jaccard = n_both / n_union if n_union else 0.0
    return {"eflomal_links": n_ef, "simalign_links": n_sa,
            "shared_links": n_both, "union_links": n_union,
            "jaccard": jaccard}


# --------------------------------------------------------------------------
# automatic sanity (not the gate)
# --------------------------------------------------------------------------

def sanity_report() -> dict:
    chapters = load_tokenized()
    man = load_sent_manifest()
    split_by_key = {c["key"]: c["split"] for c in man["chapters"]}

    n_links_total, n_content_links, n_tokens_total = 0, 0, 0
    top_content = Counter()
    dev_examples = []
    rng = random.Random(SEED)
    dev_rows = []

    for key, recs in chapters.items():
        ef_p = OUT_DIR / f"{key}.eflomal.json"
        if not ef_p.exists():
            continue
        ef = {d["row"]: d["links"] for d in json.loads(ef_p.read_text())}
        for ridx, rec in enumerate(recs):
            links = ef.get(ridx, [])
            n_tokens_total += len(rec["es_tok"])
            n_links_total += len(links)
            for i, j in links:
                es_t = rec["es_tok"][i]["lower"]
                en_t = rec["en_tok"][j]["lower"]
                if is_content(es_t, "es") and is_content(en_t, "en"):
                    n_content_links += 1
                    top_content[(es_t, en_t)] += 1
            if split_by_key.get(key) == "dev" and links:
                dev_rows.append((key, ridx, rec, links))

    rng.shuffle(dev_rows)
    for key, ridx, rec, links in dev_rows[:10]:
        i, j = links[len(links) // 2]
        dev_examples.append({
            "chapter": key, "row": ridx,
            "es_word": rec["es_tok"][i]["text"], "en_word": rec["en_tok"][j]["text"],
            "es_text": rec["es_text"], "en_text": rec["en_text"],
        })

    top30 = [{"es": es, "en": en, "count": c} for (es, en), c in top_content.most_common(30)]
    return {
        "n_links_total": n_links_total,
        "n_tokens_total": n_tokens_total,
        "link_density_links_per_token": n_links_total / n_tokens_total if n_tokens_total else 0.0,
        "content_link_share": n_content_links / n_links_total if n_links_total else 0.0,
        "dev_examples": dev_examples,
        "top30_content_links": top30,
    }


# --------------------------------------------------------------------------
# stage: sample
# --------------------------------------------------------------------------

def freq_band(count: int) -> str:
    if count >= 50:
        return "high"
    if count >= 5:
        return "mid"
    return "low"


def stage_sample() -> dict:
    man = load_sent_manifest()
    split_by_key = {c["key"]: c["split"] for c in man["chapters"]}
    chapters = load_tokenized()

    # ES word frequency over the whole (non-excluded) corpus for freq bands.
    es_freq = Counter()
    for key, recs in chapters.items():
        for rec in recs:
            for t in rec["es_tok"]:
                es_freq[t["lower"]] += 1

    candidates = []  # rows: chapter, row_idx, i, j, rec
    for key, recs in chapters.items():
        if split_by_key.get(key) != "test" or key in EXCLUDE_CHAPTERS:
            continue
        ef_p = OUT_DIR / f"{key}.eflomal.json"
        if not ef_p.exists():
            continue
        ef = {d["row"]: d["links"] for d in json.loads(ef_p.read_text())}
        for ridx, rec in enumerate(recs):
            for i, j in ef.get(ridx, []):
                es_t = rec["es_tok"][i]["lower"]
                stratum_pos = "content" if is_content(es_t, "es") else "function"
                stratum_freq = freq_band(es_freq[es_t])
                candidates.append({
                    "key": key, "ridx": ridx, "i": i, "j": j,
                    "stratum": f"{stratum_pos}|{stratum_freq}",
                })

    strata = defaultdict(list)
    for c in candidates:
        strata[c["stratum"]].append(c)

    rng = random.Random(SEED)
    strata_sizes = {k: len(v) for k, v in strata.items()}
    total = sum(strata_sizes.values())
    alloc = {}
    remaining = SAMPLE_N
    keys_sorted = sorted(strata_sizes, key=lambda k: -strata_sizes[k])
    for k in keys_sorted:
        share = strata_sizes[k] / total if total else 0
        n_k = max(1, round(share * SAMPLE_N)) if strata_sizes[k] > 0 else 0
        n_k = min(n_k, strata_sizes[k])
        alloc[k] = n_k
    # trim/pad to exactly SAMPLE_N (largest-remainder-ish fix on the biggest stratum)
    diff = SAMPLE_N - sum(alloc.values())
    if diff != 0 and keys_sorted:
        biggest = keys_sorted[0]
        alloc[biggest] = max(0, min(strata_sizes[biggest], alloc[biggest] + diff))

    rows = []
    rid = 1
    for k in sorted(alloc):
        pool = strata[k]
        rng.shuffle(pool)
        chosen = pool[:alloc[k]]
        for c in chosen:
            rec = chapters[c["key"]][c["ridx"]]
            i, j = c["i"], c["j"]
            es_word = rec["es_tok"][i]
            en_word = rec["en_tok"][j]
            es_marked = (rec["es_text"][:es_word["start"]] + "**" +
                         rec["es_text"][es_word["start"]:es_word["end"]] + "**" +
                         rec["es_text"][es_word["end"]:])
            en_marked = (rec["en_text"][:en_word["start"]] + "**" +
                         rec["en_text"][en_word["start"]:en_word["end"]] + "**" +
                         rec["en_text"][en_word["end"]:])
            rows.append({
                "id": f"GC2-{rid:03d}", "chapter": c["key"], "row": c["ridx"],
                "stratum": k,
                "es_sentence_marked": es_marked, "en_sentence_marked": en_marked,
                "judgment": "", "notes": "",
            })
            rid += 1

    rng.shuffle(rows)
    for idx, r in enumerate(rows, 1):
        r["id"] = f"GC2-{idx:03d}"

    ensure_dir(REVIEW_DIR)
    with open(GC2_CSV, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "chapter", "row", "stratum",
                                           "es_sentence_marked", "en_sentence_marked",
                                           "judgment", "notes"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    GC2_README.write_text(f"""G-C2 word-link hand-check. Sheet: gc2_word_sample.csv
({len(rows)} links, frozen; eflomal/GDFA primary aligner; sampled from TEST
chapters only, II_045 excluded as a known confound -- see quixote_wordalign.py
module docstring). SHA256 in data/quixote/word_align/manifest.json --
do not edit the file itself: copy it and export the filled copy as
gc2_word_sample_judged.csv.

For each row, read es_sentence_marked and en_sentence_marked (the linked
words are wrapped in **asterisks**) and put ONE word in `judgment`:
  correct = the marked English word(s) are a translation of the marked
            Spanish word in this sentence (a function word linked to its
            grammatical equivalent counts as correct).
  partial = related but imprecise (e.g. a near-synonym, or the link spans
            slightly more/less than the ideal word span).
  wrong   = the marked English word(s) are not a translation of the marked
            Spanish word here (a content word linked to an unrelated word
            is wrong).
Stratified by content/function word x frequency band (high/mid/low, by
in-corpus count) so the sample isn't dominated by "the"/"de". Use `notes`
for idioms, proper nouns, or anything odd.
""", encoding="utf-8")

    sha = sha256_file(GC2_CSV)
    print(f"G-C2 sample: {len(rows)} links -> {GC2_CSV} sha256={sha}")
    return {"path": str(GC2_CSV.relative_to(REPO_ROOT)), "sha256": sha,
            "readme": str(GC2_README.relative_to(REPO_ROOT)),
            "n": len(rows), "seed": SEED,
            "strata_population": strata_sizes, "allocation": alloc,
            "excluded_chapters": sorted(EXCLUDE_CHAPTERS)}


# --------------------------------------------------------------------------
def git_head() -> str:
    try:
        h = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                                capture_output=True, text=True).stdout.strip() != ""
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["tokenize", "eflomal", "simalign", "sample", "all"], default="all")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--simalign-budget-s", type=float, default=3600.0)
    args = ap.parse_args(argv)
    ensure_dir(OUT_DIR)

    meta = {"tokenize": None, "eflomal": None, "simalign": None,
            "agreement": None, "sanity": None, "gc2_sample": None}
    stages = ["tokenize", "eflomal", "simalign", "sample"] if args.stage == "all" else [args.stage]

    if "tokenize" in stages:
        meta["tokenize"] = stage_tokenize(args.threads)
    if "eflomal" in stages:
        meta["eflomal"] = stage_eflomal(args.threads)
    if "simalign" in stages:
        meta["simalign"] = stage_simalign(args.threads, args.simalign_budget_s)
    if "eflomal" in stages or "simalign" in stages:
        meta["agreement"] = compute_agreement()
        meta["sanity"] = sanity_report()
    if "sample" in stages:
        meta["gc2_sample"] = stage_sample()

    manifest = {
        "directive": "",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "git": git_head(),
        "script": "src/quixote_wordalign.py",
        "argv": sys.argv,
        "excluded_chapters": {"II_045": "confound: reordered episodes vs Ormsby, "
                                          "18 deletions and some wrong pairs; excluded from "
                                          "word linking and the G-C2 sample"},
        "tokenizer": {"regex": WORD_RE.pattern, "lowercase_for_alignment": True,
                      "offsets": "char offsets into original (non-lowered) es_text/en_text kept per token"},
        "eflomal": meta["eflomal"],
        "simalign": meta["simalign"],
        "agreement_eflomal_vs_simalign": meta["agreement"],
        "sanity_auto_not_gate": meta["sanity"],
        "gc2_sample": meta["gc2_sample"],
    }
    if any(v is not None for v in meta.values()):
        MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"manifest -> {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
