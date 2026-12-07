"""chapter-anchored sentence alignment of Don Quixote (ES pg2000) with
Ormsby's 1885 translation (EN pg996) -- vecalign on LaBSE overlap embeddings.

100-pair hand-checked sample from TEST chapters; dev = odd chapters of Part I).

Stages (each resumable; heavy imports are lazy so the parsing / sampling code
is testable under the plain `NLP` env):
  parse   -> Gutenberg strip, Part/chapter split, sentence split (pure python)
  embed   -> LaBSE embeddings of overlaps 1..MAX_OVERLAP per chapter, cached
             per chapter under data/clean/quixote_labse/ (gitignored)
  align   -> vecalign per chapter -> data/quixote/sent_align/{I,II}_NNN.tsv
  sample  -> frozen G-C1 review sheet data/quixote/review/gc1_sentence_sample.csv
  all     -> everything, then manifest.json

Run with the NLPctx interpreter, CPU:
  systemd-run --user --scope -p MemoryMax=16G -- nice -n 10 \
      "$NLP_CTX_PYTHON" -u src/quixote_align.py --stage all --threads 16
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import re
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_CLEAN, DATA_QUIXOTE, DATA_RAW, MODELS, REPO_ROOT, ensure_dir  # noqa: E402

ES_RAW = DATA_RAW / "poc" / "pg2000.txt"
EN_RAW = DATA_RAW / "poc" / "pg996.txt"
OUT_DIR = DATA_QUIXOTE / "sent_align"
REVIEW_DIR = DATA_QUIXOTE / "review"
SAMPLE_CSV = REVIEW_DIR / "gc1_sentence_sample.csv"
SAMPLE_KEY = REVIEW_DIR / "gc1_sentence_sample_key.csv"
EMB_CACHE = DATA_CLEAN / "quixote_labse"
HF_MANIFEST = MODELS / "hf" / "manifest.json"
HF_HOME = MODELS / "hf" / "cache"

LABSE_ID = "sentence-transformers/LaBSE"
EXPECTED_CHAPTERS = {"I": 52, "II": 74}
# Allowed alignment types: 1-1, 1-2, 2-1, 1-3, 3-1, 2-2 (= all n,m>=1 with
# n+m <= 4, vecalign's `make_alignment_types(4)`); 0-1 / 1-0 deletions are
# always available in vecalign's DP. Largest side is 3 -> overlaps 1..3 suffice.
ALIGN_MAX_SIZE = 4
MAX_OVERLAP = 3
VECALIGN_PARAMS = dict(
    del_percentile_frac=0.2,
    max_size_full_dp=300,
    costs_sample_size=20000,
    num_samps_for_norm=100,
    search_buffer_size=5,
)
SEED = 20260927
# LaBSE ships max_seq_length=256; 2-3 sentence overlaps of Cervantes/Ormsby prose
# (median ~45-50 tokens/sentence, p95 ~140) would be truncated, hiding 1-3/3-1
# merges. BERT position table is 512, so encode up to 512 wordpieces.
MAX_SEQ_LEN = 512
SAMPLE_N = 100
SAMPLE_MIN_PER_STRATUM = 2

# --------------------------------------------------------------------------
# Gutenberg + chapter parsing
# --------------------------------------------------------------------------

ROMAN = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100}


def roman_to_int(s: str) -> int:
    s = s.upper()
    if s in ("PRIMERO",):
        return 1
    total, prev = 0, 0
    for ch in reversed(s):
        v = ROMAN[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    return total


def strip_gutenberg(text: str) -> str:
    """Return the text strictly between the *** START / *** END markers."""
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    m0 = re.search(r"^\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*$", text, re.M)
    m1 = re.search(r"^\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG.*$", text, re.M)
    if not m0 or not m1:
        raise ValueError("Gutenberg START/END markers not found")
    return text[m0.end():m1.start()]


@dataclass
class Chapter:
    part: str  # "I" | "II"
    num: int
    title: str
    paragraphs: list[str] = field(default_factory=list)
    sentences: list[str] = field(default_factory=list)

    @property
    def key(self) -> str:
        return f"{self.part}_{self.num:03d}"

    @property
    def is_dev(self) -> bool:
        return self.part == "I" and self.num % 2 == 1


ES_HEAD = re.compile(r"^Cap[íi]tulo (primero|Primero|[IVXLC]+)\.\s*(.*)$")
# Lines that END the current chapter (front/back matter between/after Parts).
ES_STOP = re.compile(r"^(Fin|Finis|Segunda parte del ingenioso caballero.*|PR[ÓO]LOGO AL LECTOR)\s*$")
# Lines silently dropped (Part I's internal four-part division headers).
ES_SKIP = re.compile(r"^(Primera|Segunda|Tercera|Cuarta) parte del ingenioso hidalgo.*$")

EN_HEAD = re.compile(r"^CHAPTER ([IVXLC]+)\.\s*$")
EN_STOP = re.compile(r"^(Volume II|DEDICATION OF VOLUME II\.?|THE AUTHOR[’']S PREFACE)\s*$")
EN_SKIP = re.compile(r"^(\S+\.(jpg|png|gif)( \(\d+K\))?|Full Size)\s*$")
EN_BODY_START = re.compile(r"^DEDICATION OF PART I\s*$", re.M)
ES_BODY_START = re.compile(r"^Primera parte del ingenioso hidalgo", re.M)


def _paragraphs(lines: list[str]) -> list[str]:
    paras, cur = [], []
    for ln in lines:
        if ln.strip():
            cur.append(ln.strip())
        elif cur:
            paras.append(" ".join(cur))
            cur = []
    if cur:
        paras.append(" ".join(cur))
    return paras


def split_chapters(body: str, lang: str) -> list[Chapter]:
    """Split a Gutenberg body (already header-stripped) into Part I/II chapters.

    Chapter titles are kept in `Chapter.title` and excluded from the body text.
    Part changes when the chapter numbering resets to 1.
    """
    head, stop, skip = (ES_HEAD, ES_STOP, ES_SKIP) if lang == "es" else (EN_HEAD, EN_STOP, EN_SKIP)
    start_re = ES_BODY_START if lang == "es" else EN_BODY_START
    m = start_re.search(body)
    if m:
        body = body[m.start():]
    lines = body.split("\n")
    chapters: list[Chapter] = []
    cur: Chapter | None = None
    buf: list[str] = []
    in_title = False
    part = None

    def close():
        nonlocal cur, buf
        if cur is not None:
            cur.paragraphs = _paragraphs(buf)
            chapters.append(cur)
        cur, buf = None, []

    for ln in lines:
        s = ln.strip()
        hm = head.match(s)
        if hm:
            close()
            num = roman_to_int(hm.group(1))
            if num == 1:
                part = "I" if part is None else "II"
            title = hm.group(2).strip() if lang == "es" else ""
            cur = Chapter(part=part, num=num, title=title)
            in_title = True
            continue
        if cur is None:
            continue
        if in_title:
            if s == "" or EN_SKIP.match(s):
                if cur.title or lang == "es":
                    in_title = False
                continue
            cur.title = (cur.title + " " + s).strip()
            continue
        if stop.match(s):
            close()
            continue
        if skip.match(s):
            continue
        buf.append(ln)
    close()
    return chapters


def check_chapters(es: list[Chapter], en: list[Chapter]) -> list[str]:
    """Return a list of problems (empty = both sides agree on 52 + 74)."""
    probs = []
    for side, chs in (("es", es), ("en", en)):
        for part, n in EXPECTED_CHAPTERS.items():
            nums = [c.num for c in chs if c.part == part]
            if nums != list(range(1, n + 1)):
                probs.append(f"{side} Part {part}: got {len(nums)} chapters, non-sequential={nums != sorted(nums)}")
        for c in chs:
            if not c.paragraphs:
                probs.append(f"{side} {c.key}: empty body")
    if [c.key for c in es] != [c.key for c in en]:
        probs.append("chapter keys differ between es and en")
    return probs


# --------------------------------------------------------------------------
# Sentence splitting (rule-based, ES + EN)
# --------------------------------------------------------------------------

ABBREV = {
    "es": {"sr", "sra", "srta", "dña", "dª", "ud", "uds", "vd", "vds", "vm", "sm", "pág", "cap", "fr",
           "fray", "sto", "sta", "núm", "etc_no"},
    "en": {"mr", "mrs", "messrs", "dr", "st", "mt", "no", "viz", "vol", "ch", "cf", "ie", "eg", "sr"},
}
OPENERS = "¿¡«“‘\"'([—–-"
CLOSERS = "”’»\"')]"
_BOUND = re.compile(r"([.!?…]+)([" + re.escape(CLOSERS) + r"]*)(\s+)")


def normalize_text(s: str, lang: str) -> str:
    s = s.replace("``", "“").replace("''", "”")
    if lang == "en":
        s = re.sub(r"(?<!\w)_|_(?!\w)", "", s)  # _italics_ markers
    return re.sub(r"\s+", " ", s).strip()


def _is_boundary(text: str, m: re.Match, lang: str) -> bool:
    punct = m.group(1)
    rest = text[m.end():]
    if not rest:
        return True
    # previous token (for abbreviation / initial check)
    before = text[:m.start()]
    tok = re.search(r"([\wªº]+)$", before)
    prev = tok.group(1) if tok else ""
    if punct == "." and not m.group(2):
        if prev.lower() in ABBREV[lang]:
            return False
        if len(prev) == 1 and prev.isalpha() and prev.isupper():  # initials: D. Quijote, S. M.
            return False
    # what starts the next sentence?
    r = rest.lstrip()
    if r[:1] in ("—", "–", "-"):
        r = r.lstrip("—–-").lstrip()
    nxt = r[:1]
    if not nxt:
        return False
    if nxt in "¿¡«“‘\"'(":
        return True
    return nxt.isupper() or nxt.isdigit()


def split_sentences(paragraph: str, lang: str) -> list[str]:
    """Split one paragraph into sentences.

    Boundary = [.!?…] (+ closing quotes) + space, followed by an uppercase letter,
    an opening mark (¿ ¡ « “), or a dialogue dash whose next letter is uppercase.
    A dash followed by lowercase is a dialogue tag (`—dijo Sancho`), not a break;
    `Sr.`/`D.`-style abbreviations and single-capital initials never break.
    """
    text = normalize_text(paragraph, lang)
    out, start = [], 0
    for m in _BOUND.finditer(text):
        if _is_boundary(text, m, lang):
            seg = text[start:m.end()].strip()
            if seg:
                out.append(seg)
            start = m.end()
    tail = text[start:].strip()
    if tail:
        out.append(tail)
    return out


def sentence_split_chapter(ch: Chapter, lang: str) -> list[str]:
    sents = []
    for p in ch.paragraphs:
        sents.extend(split_sentences(p, lang))
    ch.sentences = sents
    return sents


def load_corpus() -> tuple[list[Chapter], list[Chapter]]:
    es = split_chapters(strip_gutenberg(ES_RAW.read_text(encoding="utf-8")), "es")
    en = split_chapters(strip_gutenberg(EN_RAW.read_text(encoding="utf-8")), "en")
    for c in es:
        sentence_split_chapter(c, "es")
    for c in en:
        sentence_split_chapter(c, "en")
    return es, en


# --------------------------------------------------------------------------
# Embedding + vecalign (heavy imports lazily)
# --------------------------------------------------------------------------

def labse_revision() -> str:
    man = json.loads(HF_MANIFEST.read_text())
    for m in man["models"]:
        if m["id"] == LABSE_ID:
            return m["revision"]
    raise KeyError(LABSE_ID)


def overlap_strings(sents: list[str], n_overlap: int) -> list[list[str]]:
    from vecalign.dp_utils import layer, preprocess_line, MAX_LINE_CHARS
    lines = [preprocess_line(s) for s in sents]
    return [[s[:MAX_LINE_CHARS] for s in layer(lines, k)] for k in range(1, n_overlap + 1)]


_MODEL = None


def get_model(threads: int):
    global _MODEL
    if _MODEL is None:
        os.environ.setdefault("HF_HOME", str(HF_HOME))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only (GPU needs a ledger claim)
        import torch
        torch.set_num_threads(threads)
        from sentence_transformers import SentenceTransformer
        _MODEL = SentenceTransformer(LABSE_ID, revision=labse_revision(), device="cpu",
                                     cache_folder=str(HF_HOME / "hub"))
        _MODEL.max_seq_length = MAX_SEQ_LEN
    return _MODEL


def embed_chapter(key: str, sents: list[str], lang: str, threads: int, batch_size: int = 64):
    """Return float32 array (MAX_OVERLAP, n, d); cached per chapter/lang."""
    import numpy as np
    path = EMB_CACHE / f"{lang}_{key}.npy"
    txt = [s for layer_ in overlap_strings(sents, MAX_OVERLAP) for s in layer_]
    h = hashlib.sha256((f"{labse_revision()}|{MAX_SEQ_LEN}\n" + "\n".join(txt)).encode()).hexdigest()[:16]
    meta = path.with_suffix(".sha")
    if path.exists() and meta.exists() and meta.read_text().strip() == h:
        return np.load(path)
    uniq = sorted(set(txt))
    model = get_model(threads)
    vecs = model.encode(uniq, batch_size=batch_size, convert_to_numpy=True,
                        normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    idx = {s: i for i, s in enumerate(uniq)}
    n = len(sents)
    arr = np.stack([vecs[idx[s]] for s in txt]).reshape(MAX_OVERLAP, n, -1)
    ensure_dir(EMB_CACHE)
    np.save(path, arr)
    meta.write_text(h)
    return arr


def align_chapter(v_es, v_en, seed: int):
    """Run vecalign on (overlap, n, d) arrays; returns [(es_ids, en_ids, cost)]."""
    import numpy as np
    from math import ceil
    from vecalign.dp_utils import make_alignment_types, vecalign
    random.seed(seed)
    np.random.seed(seed)
    types = make_alignment_types(ALIGN_MAX_SIZE)
    width_over2 = ceil(max(ALIGN_MAX_SIZE, ALIGN_MAX_SIZE) / 2.0) + VECALIGN_PARAMS["search_buffer_size"]
    stack = vecalign(vecs0=v_es.copy(), vecs1=v_en.copy(), final_alignment_types=types,
                     del_percentile_frac=VECALIGN_PARAMS["del_percentile_frac"],
                     width_over2=width_over2,
                     max_size_full_dp=VECALIGN_PARAMS["max_size_full_dp"],
                     costs_sample_size=VECALIGN_PARAMS["costs_sample_size"],
                     num_samps_for_norm=VECALIGN_PARAMS["num_samps_for_norm"])
    al = stack[0]["final_alignments"]
    sc = stack[0]["alignment_scores"]
    return [(list(a), list(b), float(c)) for (a, b), c in zip(al, sc)]


TSV_COLS = ["es_ids", "en_ids", "es_text", "en_text", "cost"]


def write_chapter_tsv(path: Path, rows, es_sents, en_sents):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(TSV_COLS)
        for a, b, c in rows:
            w.writerow([",".join(map(str, a)), ",".join(map(str, b)),
                        " ".join(es_sents[i] for i in a), " ".join(en_sents[j] for j in b),
                        f"{c:.6f}"])


def read_chapter_tsv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def atype(es_ids: str, en_ids: str) -> str:
    n = len(es_ids.split(",")) if es_ids else 0
    m = len(en_ids.split(",")) if en_ids else 0
    return f"{n}-{m}"


# --------------------------------------------------------------------------
# G-C1 review sample (stratified by Part x alignment type, TEST chapters only)
# --------------------------------------------------------------------------

def allocate(strata_sizes: dict, n: int, min_per: int) -> dict:
    """Proportional allocation with a floor; largest-remainder rounding."""
    keys = sorted(k for k, v in strata_sizes.items() if v > 0)
    alloc = {k: min(min_per, strata_sizes[k]) for k in keys}
    left = n - sum(alloc.values())
    if left < 0:
        raise ValueError("too many strata for n with this floor")
    cap = {k: strata_sizes[k] - alloc[k] for k in keys}
    tot = sum(cap.values())
    if tot == 0:
        return alloc
    quota = {k: left * cap[k] / tot for k in keys}
    base = {k: min(int(quota[k]), cap[k]) for k in keys}
    rem = left - sum(base.values())
    for k in sorted(keys, key=lambda k: (-(quota[k] - int(quota[k])), k)):
        if rem <= 0:
            break
        if base[k] < cap[k]:
            base[k] += 1
            rem -= 1
    return {k: alloc[k] + base[k] for k in keys}


def build_sample(pairs: list[dict], n: int = SAMPLE_N, seed: int = SEED,
                 min_per: int = SAMPLE_MIN_PER_STRATUM) -> tuple[list[dict], dict]:
    """pairs: dicts with part, chapter(key), es_ids, en_ids, es_text, en_text, cost, is_dev.

    Excludes dev chapters and deletions (0-m / n-0): G-C1 is precision over
    aligned pairs. Deterministic given (pairs order, seed).
    """
    pool = [p for p in pairs if not p["is_dev"] and p["es_ids"] and p["en_ids"]]
    strata: dict[str, list[dict]] = {}
    for p in pool:
        strata.setdefault(f"{p['part']}|{atype(p['es_ids'], p['en_ids'])}", []).append(p)
    sizes = {k: len(v) for k, v in strata.items()}
    alloc = allocate(sizes, n, min_per)
    rng = random.Random(seed)
    chosen = []
    for k in sorted(alloc):
        chosen.extend(rng.sample(strata[k], alloc[k]))
    rng.shuffle(chosen)
    rows = []
    for i, p in enumerate(chosen, 1):
        rows.append({"id": f"GC1-{i:03d}", "chapter": p["chapter"], "es_text": p["es_text"],
                     "en_text": p["en_text"], "alignment_type": atype(p["es_ids"], p["en_ids"]),
                     "judgment": "", "notes": "",
                     "_es_ids": p["es_ids"], "_en_ids": p["en_ids"], "_cost": p["cost"], "_part": p["part"]})
    return rows, {"strata_population": sizes, "allocation": alloc}


SHEET_COLS = ["id", "chapter", "es_text", "en_text", "alignment_type", "judgment", "notes"]


def freeze_sample(rows: list[dict], path: Path, key_path: Path) -> str:
    """Write the review sheet (+ id->sentence-id key), chmod 444, return sheet SHA256.

    Refuses to overwrite an existing frozen sheet (hand-curated once written).
    """
    if path.exists():
        raise FileExistsError(f"{path} already frozen; back it up and remove deliberately to re-sample")
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=SHEET_COLS, extrasaction="ignore", lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    with open(key_path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "part", "chapter", "es_ids", "en_ids", "alignment_type", "cost"])
        for r in rows:
            w.writerow([r["id"], r["_part"], r["chapter"], r["_es_ids"], r["_en_ids"], r["alignment_type"], r["_cost"]])
    os.chmod(path, 0o444)
    os.chmod(key_path, 0o444)
    return sha256_file(path)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


README = """G-C1 sentence-alignment hand-check. Sheet: gc1_sentence_sample.csv (100 pairs, frozen; SHA256 in data/quixote/sent_align/manifest.json -- do not edit the file itself: import it into Google Sheets / a copy and export the filled copy as gc1_sentence_sample_judged.csv).
For each row, read es_text (Cervantes) and en_text (Ormsby 1885) and put ONE word in `judgment`: correct / partial / wrong.
correct = the English sentence(s) translate the Spanish sentence(s) with nothing major missing or added (a word or short phrase of translator's liberty is fine).
partial = they overlap in meaning but a clause or sentence on either side belongs to a neighbouring pair (boundary off by one piece); wrong = they are not translations of each other.
Judge independently, ignore alignment_type while judging, and use `notes` for anything odd (verse, interpolated tale, archaic wording).
"""


# --------------------------------------------------------------------------
# Driver
# --------------------------------------------------------------------------

def sanity(pairs: list[dict], seed: int = SEED) -> dict:
    """Automatic sanity stats. Example pairs come from DEV
    chapters only so nothing from the frozen TEST review pool is shown early."""
    import math
    import statistics as st
    hist = Counter(atype(p["es_ids"], p["en_ids"]) for p in pairs)
    tot = sum(hist.values())
    aligned = [p for p in pairs if p["es_ids"] and p["en_ids"]]
    costs = sorted(float(p["cost"]) for p in aligned)
    q_ = lambda xs, f: xs[min(len(xs) - 1, int(f * len(xs)))]  # noqa: E731
    lr = [math.log(len(p["en_text"]) / len(p["es_text"])) for p in aligned]
    med = st.median(lr)
    mad = st.median(abs(x - med) for x in lr)
    out_idx = [i for i, x in enumerate(lr) if abs(x - med) > 3 * 1.4826 * mad]
    dels = [p for p in pairs if not (p["es_ids"] and p["en_ids"])]
    rng = random.Random(seed)
    dev = [p for p in aligned if p["is_dev"]]
    ex = rng.sample(dev, min(5, len(dev)))
    return {
        "share_1_1": round(hist.get("1-1", 0) / tot, 4),
        "histogram": dict(sorted(hist.items(), key=lambda kv: -kv[1])),
        "cost_aligned_pctl": {k: round(q_(costs, f), 4) for k, f in
                              (("p05", .05), ("p25", .25), ("p50", .5), ("p75", .75), ("p95", .95), ("max", 1.0))},
        "len_ratio_en_es_median": round(math.exp(med), 3),
        "len_ratio_outliers_3mad": len(out_idx),
        "len_ratio_outlier_share": round(len(out_idx) / len(aligned), 4),
        "deletions": {"es_only_1-0": sum(1 for p in dels if p["es_ids"]), "en_only_0-1": sum(1 for p in dels if p["en_ids"])},
        "deletion_chapters_top": Counter(p["chapter"] for p in dels).most_common(8),
        "examples_dev": [{"chapter": p["chapter"], "type": atype(p["es_ids"], p["en_ids"]), "cost": p["cost"],
                          "es": p["es_text"][:220], "en": p["en_text"][:220]} for p in ex],
    }


def git_head() -> str:
    import subprocess
    try:
        h = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"], capture_output=True, text=True).stdout.strip() != ""
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["parse", "embed", "align", "sample", "all"], default="all")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--chapters", nargs="*", help="restrict to chapter keys, e.g. I_001 II_010 (smoke)")
    args = ap.parse_args(argv)
    t_start = time.time()

    es, en = load_corpus()
    probs = check_chapters(es, en)
    print(f"chapters: es={len(es)} en={len(en)} "
          f"(I: {sum(c.part == 'I' for c in es)}/{sum(c.part == 'I' for c in en)}, "
          f"II: {sum(c.part == 'II' for c in es)}/{sum(c.part == 'II' for c in en)}); problems={probs or 'none'}")
    if probs:
        sys.exit("FATAL: chapter structure mismatch: " + "; ".join(probs))
    n_es = sum(len(c.sentences) for c in es)
    n_en = sum(len(c.sentences) for c in en)
    print(f"sentences: es={n_es} en={n_en}")
    if args.stage == "parse":
        return
    pairs_ch = list(zip(es, en))
    if args.chapters:
        pairs_ch = [(a, b) for a, b in pairs_ch if a.key in set(args.chapters)]

    timings = {}
    if args.stage in ("embed", "align", "all"):
        t0 = time.time()
        ensure_dir(OUT_DIR)
        for i, (ce, cn) in enumerate(pairs_ch, 1):
            tc = time.time()
            ve = embed_chapter(ce.key, ce.sentences, "es", args.threads, args.batch_size)
            vn = embed_chapter(cn.key, cn.sentences, "en", args.threads, args.batch_size)
            if args.stage != "embed":
                rows = align_chapter(ve, vn, SEED)
                write_chapter_tsv(OUT_DIR / f"{ce.key}.tsv", rows, ce.sentences, cn.sentences)
            print(f"[{i}/{len(pairs_ch)}] {ce.key} es={len(ce.sentences)} en={len(cn.sentences)} "
                  f"{time.time() - tc:.1f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
        timings["embed_align_s"] = round(time.time() - t0, 1)

    if args.stage in ("sample", "all") and not args.chapters:
        all_pairs = []
        for ce in es:
            p = OUT_DIR / f"{ce.key}.tsv"
            for r in read_chapter_tsv(p):
                all_pairs.append({**r, "part": ce.part, "chapter": ce.key, "is_dev": ce.is_dev})
        hist = Counter(atype(r["es_ids"], r["en_ids"]) for r in all_pairs)
        manifest_path = OUT_DIR / "manifest.json"
        old = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
        if SAMPLE_CSV.exists():
            sample_sha = sha256_file(SAMPLE_CSV)
            sample_meta = old.get("gc1_sample", {})
            if sample_meta.get("sha256") != sample_sha:
                sys.exit("FATAL: frozen sample SHA mismatch vs manifest")
        else:
            rows, meta = build_sample(all_pairs)
            sample_sha = freeze_sample(rows, SAMPLE_CSV, SAMPLE_KEY)
            (REVIEW_DIR / "README.md").write_text(README, encoding="utf-8")
            sample_meta = {"path": str(SAMPLE_CSV.relative_to(REPO_ROOT)), "sha256": sample_sha,
                           "key_path": str(SAMPLE_KEY.relative_to(REPO_ROOT)),
                           "key_sha256": sha256_file(SAMPLE_KEY),
                           "frozen_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "seed": SEED, "n": SAMPLE_N,
                           "min_per_stratum": SAMPLE_MIN_PER_STRATUM,
                           "pool": "TEST chapters only (Part I even + all Part II); deletions (0-m/n-0) excluded",
                           **meta}
        san = sanity(all_pairs)
        print("SANITY (not the gate):", json.dumps(san, ensure_ascii=False, indent=1))
        hf = json.loads(HF_MANIFEST.read_text())
        labse = next(m for m in hf["models"] if m["id"] == LABSE_ID)
        import vecalign  # noqa: F401  (version via importlib.metadata)
        from importlib.metadata import version
        manifest = {
            "directive": "",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "git": git_head(),
            "script": "src/quixote_align.py", "argv": sys.argv,
            "interpreter": sys.executable,
            "sources": {k: {"path": str(p.relative_to(REPO_ROOT)), "sha256": sha256_file(p)}
                        for k, p in (("es", ES_RAW), ("en", EN_RAW))},
            "encoder": {"id": LABSE_ID, "revision": labse["revision"], "licence": labse["licence"],
                        "normalize_embeddings": True, "device": "cpu", "max_seq_length": MAX_SEQ_LEN},
            "hf_manifest": "models/hf/manifest.json",
            "versions": {k: version(k) for k in ("vecalign", "sentence-transformers", "torch", "transformers", "numpy")},
            "aligner": {"name": "vecalign (Thompson & Koehn 2019)", "alignment_max_size": ALIGN_MAX_SIZE,
                        "types": ["1-1", "1-2", "2-1", "1-3", "3-1", "2-2", "1-0", "0-1"],
                        "overlaps_embedded": MAX_OVERLAP, "seed": SEED, **VECALIGN_PARAMS},
            "splitter": {"name": "quixote_align.split_sentences (rule-based, ES+EN)",
                         "rules": "break after [.!?…]+closers+space if next is uppercase/digit/¿¡«“ or dash+uppercase; "
                                  "dash+lowercase = dialogue tag (no break); abbreviations + single-capital initials never break",
                         "abbreviations": {k: sorted(v) for k, v in ABBREV.items()},
                         "normalization": "``->“, ''->”, EN _italics_ underscores removed, whitespace collapsed; "
                                          "paragraphs = blank-line blocks (verse stanzas joined)"},
            "structure": {
                "chapters": {"I": EXPECTED_CHAPTERS["I"], "II": EXPECTED_CHAPTERS["II"], "matched": len(es)},
                "excluded_es": "Gutenberg header/footer; Part I front matter (tasa, erratas, privilegio, dedicatoria, prólogo, "
                               "preliminary verses); Part I internal 'Primera..Cuarta parte' headers; 'Finis'/'Fin'; "
                               "Part II front matter (tasa, aprobaciones, dedicatoria, prólogo); chapter titles (kept in chapters table)",
                "excluded_en": "Gutenberg header/footer; editor's note; contents; Ormsby's Introduction/Preface; author's preface; "
                               "commendatory verses; dedications; Doré image lines ('pNNN.jpg', 'Full Size'); 'Volume II' "
                               "front matter; chapter titles (kept in chapters table)",
                "footnotes_en": "none present in PG #996 (0 bracket/asterisk/dagger/numbered note markers in the body); nothing to exclude",
                "dev_split": "odd chapters of Part I (26); test = even Part I (26) + all Part II (74)",
            },
            "counts": {"sentences_es": n_es, "sentences_en": n_en, "pairs": len(all_pairs),
                       "alignment_type_histogram": dict(sorted(hist.items(), key=lambda kv: -kv[1]))},
            "chapters": [{"key": ce.key, "part": ce.part, "num": ce.num, "split": "dev" if ce.is_dev else "test",
                          "title_es": ce.title, "title_en": cn.title, "n_es": len(ce.sentences), "n_en": len(cn.sentences),
                          "tsv": f"data/quixote/sent_align/{ce.key}.tsv",
                          "tsv_sha256": sha256_file(OUT_DIR / f"{ce.key}.tsv")} for ce, cn in zip(es, en)],
            "gc1_sample": sample_meta,
            "sanity_auto_not_gate": san,
            "timings": {**old.get("timings", {}), **timings},
        }
        manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"manifest -> {manifest_path}; histogram {dict(hist)}; sample sha256 {sample_sha}")
    print(f"total {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
