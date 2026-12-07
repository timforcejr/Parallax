"""Motteux (PG #35993) sentence + word alignment against the ES sentences.

Second English translation for the within-language translator baseline
. The sentence-alignment recipe (rule-based
splitter, LaBSE overlaps 1..3, vecalign with the same params/seed) and the 
word-alignment config (lower-cased WORD_RE tokens, eflomal model=3 n_samplers=3,
GDFA) are reused *unchanged* by importing them from `quixote_align` /
`quixote_wordalign`; artifacts are read only.

EDITION CAVEAT (found at fetch time): the only Motteux text on Project Gutenberg
is #35993, the 1846/1848 James Burns edition "divested of cumbrous matter, and
revised for general reading" -- Motteux's translation "principally adhered to",
abridged to 96 continuously numbered chapters (Ormsby/pg2000: 52 + 74). It is
not the Ozell revision the directive names. Interpolated tales are cut and
chapters merged, so 's 1:1 chapter anchoring is impossible. The one added
step is `map`: every Motteux sentence votes for the ES chapter of its LaBSE
nearest neighbour; Motteux chapters whose ES spans overlap or cross are merged
into monotone *blocks* (ES chapter range <-> Motteux chapter range), and
vecalign runs inside each block exactly as runs inside a chapter. ES
chapters in no block (cut by the editor) count as unaligned in the yield.

Stages (resumable; heavy imports lazy, so the pure parts test under `NLP`):
  parse     Motteux strip/chapter/sentence split; counts
  probe     contract sanity probe: ES I_001 <-> Motteux M_001 end to end
            (vecalign yield + ENmod OOV); no mapping needed for chapter 1
  map       chapter-block map -> data/quixote/motteux/chapter_map.json
  align     vecalign per block -> data/quixote/motteux/sent_align/<block>.tsv
  wordalign tokenize + eflomal/GDFA -> data/quixote/motteux/word_align/
            (+ ES-token-keyed link tables for Motteux and, derived read-only
            from Ormsby)
  oov       ENmod (models/era/enmod/full.kv) OOV of Motteux vs Ormsby tokens,
            raw and after src/normalize.py
  all       parse -> map -> align -> wordalign -> oov -> manifest

Run with the NLPctx interpreter (vecalign, LaBSE, eflomal live there), CPU:
  systemd-run --user --scope -p MemoryMax=16G -- nice -n 10 \
      "$NLP_CTX_PYTHON" -u src/motteux_align.py --stage all --threads 16
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import quixote_align as qa  # noqa: E402
from paths import DATA_QUIXOTE, DATA_RAW, MODELS, REPO_ROOT, ensure_dir  # noqa: E402

MOT_RAW = DATA_RAW / "motteux" / "pg35993.txt"
RAW_MANIFEST = DATA_RAW / "motteux" / "manifest.json"
OUT_ROOT = DATA_QUIXOTE / "motteux"
SENT_DIR = OUT_ROOT / "sent_align"
WA_DIR = OUT_ROOT / "word_align"
MAP_PATH = OUT_ROOT / "chapter_map.json"
MANIFEST_PATH = OUT_ROOT / "manifest.json"
WORD_ALIGN_DIR = DATA_QUIXOTE / "word_align"
ENMOD_KV = MODELS / "era" / "enmod" / "full.kv"

N_MOT_CHAPTERS = 96
EXCLUDE_ES_CHAPTERS = {"II_045"}  # exclusion, kept for Ormsby parity
# map stage: a Motteux sentence votes only if its best ES cosine >= MAP_MIN_COS;
# a Motteux chapter links to an ES chapter with >= max(MAP_MIN_VOTES,
# MAP_MIN_SHARE * its votes). Fixed before the full run (probe-independent).
MAP_MIN_COS = 0.5
MAP_MIN_VOTES = 3
MAP_MIN_SHARE = 0.10

# --------------------------------------------------------------------------
# parse (pure python)
# --------------------------------------------------------------------------

M_HEAD = re.compile(r"^CHAPTER ([IVXLC]+)\.\s*$")
FINIS = re.compile(r"^\[Illustration: Finis\.\]\s*$", re.M)
ILLUS = re.compile(r"\[Illustration[^\]]*\]")
FOOT_PARA = re.compile(r"^\[\d+\]\s")
FOOT_MARK = re.compile(r"\[\d+\]")


def split_motteux(body: str) -> list[qa.Chapter]:
    """Gutenberg-stripped Motteux body -> chapters M_001..M_096.

    Body = first 'CHAPTER I.' line .. '[Illustration: Finis.]' (publisher's
    catalogue after it dropped). Illustration captions and footnote
    paragraphs ('[N] ...') are removed, inline '[N]' markers stripped; the
    italic title paragraph after each heading is kept in `title`.
    """
    m = FINIS.search(body)
    if m:
        body = body[:m.start()]
    body = ILLUS.sub("", body)
    chapters: list[qa.Chapter] = []
    cur, buf, in_title = None, [], False

    def close():
        nonlocal cur, buf
        if cur is not None:
            paras = [FOOT_MARK.sub("", p) for p in qa._paragraphs(buf) if not FOOT_PARA.match(p)]
            cur.paragraphs = [re.sub(r"\s+", " ", p).strip() for p in paras if p.strip()]
            chapters.append(cur)
        cur, buf = None, []

    for ln in body.split("\n"):
        s = ln.strip()
        hm = M_HEAD.match(s)
        if hm:
            close()
            cur = qa.Chapter(part="M", num=qa.roman_to_int(hm.group(1)), title="")
            in_title = True
            continue
        if cur is None:
            continue
        if in_title:
            if not s:
                if cur.title:
                    in_title = False
                continue
            cur.title = (cur.title + " " + s.strip("_")).strip()
            continue
        buf.append(ln)
    close()
    return chapters


def load_motteux(path: Path = MOT_RAW) -> list[qa.Chapter]:
    chs = split_motteux(qa.strip_gutenberg(path.read_text(encoding="utf-8")))
    for c in chs:
        qa.sentence_split_chapter(c, "en")
    return chs


def check_motteux(chs: list[qa.Chapter]) -> list[str]:
    probs = []
    if [c.num for c in chs] != list(range(1, N_MOT_CHAPTERS + 1)):
        probs.append(f"motteux: got {len(chs)} chapters, expected 1..{N_MOT_CHAPTERS}")
    probs += [f"motteux {c.key}: empty body" for c in chs if not c.sentences]
    return probs


def load_es() -> list[qa.Chapter]:
    """The ES chapters/sentences, re-derived with the unchanged parser."""
    es = qa.split_chapters(qa.strip_gutenberg(qa.ES_RAW.read_text(encoding="utf-8")), "es")
    for c in es:
        qa.sentence_split_chapter(c, "es")
    return es


# --------------------------------------------------------------------------
# map: chapter blocks (pure given the vote matrix)
# --------------------------------------------------------------------------

def chapter_votes(mot_vecs: list, es_vecs: list, min_cos: float = MAP_MIN_COS):
    """mot_vecs/es_vecs: per-chapter (n_i, d) L2-normalised arrays.
    Returns (votes[n_mot_ch, n_es_ch] int, n_voting, n_total)."""
    import numpy as np
    E = np.concatenate(es_vecs, 0)
    es_ch = np.concatenate([np.full(len(v), i) for i, v in enumerate(es_vecs)])
    votes = np.zeros((len(mot_vecs), len(es_vecs)), dtype=np.int64)
    n_vote = n_tot = 0
    for m, M in enumerate(mot_vecs):
        if len(M) == 0:
            continue
        S = M @ E.T
        best = S.argmax(1)
        ok = S[np.arange(len(M)), best] >= min_cos
        np.add.at(votes[m], es_ch[best[ok]], 1)
        n_vote += int(ok.sum())
        n_tot += len(M)
    return votes, n_vote, n_tot


def build_blocks(votes, min_votes: int = MAP_MIN_VOTES, min_share: float = MAP_MIN_SHARE) -> list[dict]:
    """Monotone blocks from a (n_mot, n_es) vote matrix.

    Each Motteux chapter m spans [min e, max e] over its linked ES chapters;
    consecutive spans that overlap or cross are merged (stack merge), so the
    result is ordered, non-overlapping ES ranges each paired with a contiguous
    Motteux range. Motteux chapters with no link go into `unlinked`.
    """
    blocks: list[dict] = []
    unlinked = []
    for m in range(votes.shape[0]):
        row = votes[m]
        thr = max(min_votes, min_share * row.sum())
        linked = [e for e in range(len(row)) if row[e] >= thr]
        if not linked:
            unlinked.append(m)
            continue
        cur = {"mot": [m], "lo": min(linked), "hi": max(linked)}
        while blocks and cur["lo"] <= blocks[-1]["hi"]:
            prev = blocks.pop()
            cur = {"mot": prev["mot"] + cur["mot"], "lo": min(prev["lo"], cur["lo"]),
                   "hi": max(prev["hi"], cur["hi"])}
        blocks.append(cur)
    out = []
    for b in blocks:
        mot = list(range(min(b["mot"]), max(b["mot"]) + 1))
        out.append({"mot": mot, "es": list(range(b["lo"], b["hi"] + 1))})
    # an unlinked Motteux chapter sandwiched inside a block's Motteux range is absorbed
    absorbed = {m for b in out for m in b["mot"]}
    return out + ([{"unlinked_mot": [m for m in unlinked if m not in absorbed]}] if unlinked else [])


def block_key(i: int, es_keys: list[str]) -> str:
    return f"B{i:02d}_{es_keys[0]}" + (f"-{es_keys[-1]}" if len(es_keys) > 1 else "")


# --------------------------------------------------------------------------
# ES-token keys (shared by Motteux and the read-only Ormsby derivation)
# --------------------------------------------------------------------------

def es_token_keys(sent_refs: list[tuple[str, int]], es_by_key: dict) -> tuple[str, list[dict]]:
    """[(es_chapter, sent_id)] -> (joined es_text, tokens with es_chapter/es_sent/es_tok).

    Tokenises each ES sentence separately and shifts offsets; identical to
    `tokenize(" ".join(sentences))` because WORD_RE never spans a space.
    """
    from quixote_wordalign import tokenize
    text, toks, off = "", [], 0
    for n, (ck, sid) in enumerate(sent_refs):
        s = es_by_key[ck].sentences[sid]
        if n:
            text += " "
            off += 1
        for k, t in enumerate(tokenize(s)):
            toks.append({**t, "start": t["start"] + off, "end": t["end"] + off,
                         "es_chapter": ck, "es_sent": sid, "es_tok": k})
        text += s
        off += len(s)
    return text, toks


def parse_ids(s: str) -> list[tuple[str, int]]:
    """'I_012:3,I_012:4' -> [('I_012', 3), ('I_012', 4)]; '' -> []."""
    out = []
    for x in filter(None, s.split(",")):
        k, i = x.rsplit(":", 1)
        out.append((k, int(i)))
    return out


# --------------------------------------------------------------------------
# heavy stages
# --------------------------------------------------------------------------

def _layer1(sents: list[str], tag: str, threads: int, batch_size: int):
    """LaBSE vectors of single sentences, preprocessed as vecalign layer 1."""
    import numpy as np
    from vecalign.dp_utils import MAX_LINE_CHARS, preprocess_line
    txt = [preprocess_line(s)[:MAX_LINE_CHARS] for s in sents]
    h = hashlib.sha256((f"{qa.labse_revision()}|{qa.MAX_SEQ_LEN}\n" + "\n".join(txt)).encode()).hexdigest()[:16]
    path = qa.EMB_CACHE / f"{tag}_layer1_{h}.npy"
    if path.exists():
        return np.load(path)
    v = qa.get_model(threads).encode(txt, batch_size=batch_size, convert_to_numpy=True,
                                     normalize_embeddings=True, show_progress_bar=False).astype(np.float32)
    ensure_dir(qa.EMB_CACHE)
    np.save(path, v)
    return v


def stage_map(es, mot, threads, batch_size) -> dict:
    import numpy as np
    mot_all = [s for c in mot for s in c.sentences]
    V = _layer1(mot_all, "mot", threads, batch_size)
    cuts = np.cumsum([0] + [len(c.sentences) for c in mot])
    mot_vecs = [V[cuts[i]:cuts[i + 1]] for i in range(len(mot))]
    es_vecs = [qa.embed_chapter(c.key, c.sentences, "es", threads, batch_size)[0] for c in es]
    votes, n_vote, n_tot = chapter_votes(mot_vecs, es_vecs)
    raw = build_blocks(votes)
    blocks = [b for b in raw if "mot" in b]
    unl = next((b["unlinked_mot"] for b in raw if "unlinked_mot" in b), [])
    in_block = {e for b in blocks for e in b["es"]}
    out = {"params": {"min_cos": MAP_MIN_COS, "min_votes": MAP_MIN_VOTES, "min_share": MAP_MIN_SHARE},
           "motteux_sentences_voting": n_vote, "motteux_sentences": n_tot,
           "blocks": [{"key": block_key(i, [es[e].key for e in b["es"]]),
                       "es": [es[e].key for e in b["es"]], "motteux": [mot[m].key for m in b["mot"]],
                       "votes": {mot[m].key: {es[e].key: int(votes[m, e]) for e in np.nonzero(votes[m])[0]
                                             if votes[m, e] >= MAP_MIN_VOTES} for m in b["mot"]}}
                      for i, b in enumerate(blocks)],
           "es_unmapped": [c.key for i, c in enumerate(es) if i not in in_block],
           "motteux_unlinked": [mot[m].key for m in unl]}
    ensure_dir(OUT_ROOT)
    MAP_PATH.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"map: {len(blocks)} blocks; ES unmapped {len(out['es_unmapped'])}; "
          f"Motteux unlinked {out['motteux_unlinked']}; voting {n_vote}/{n_tot} -> {MAP_PATH}", flush=True)
    return out


def write_block_tsv(path: Path, rows, es_refs, mot_refs, es_by_key, mot_by_key):
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL, lineterminator="\n")
        w.writerow(qa.TSV_COLS)
        for a, b, c in rows:
            w.writerow([",".join(f"{es_refs[i][0]}:{es_refs[i][1]}" for i in a),
                        ",".join(f"{mot_refs[j][0]}:{mot_refs[j][1]}" for j in b),
                        " ".join(es_by_key[es_refs[i][0]].sentences[es_refs[i][1]] for i in a),
                        " ".join(mot_by_key[mot_refs[j][0]].sentences[mot_refs[j][1]] for j in b),
                        f"{c:.6f}"])


def align_block(key, es_keys, mot_keys, es_by_key, mot_by_key, threads, batch_size, out_dir=SENT_DIR):
    es_refs = [(k, i) for k in es_keys for i in range(len(es_by_key[k].sentences))]
    mot_refs = [(k, i) for k in mot_keys for i in range(len(mot_by_key[k].sentences))]
    es_s = [es_by_key[k].sentences[i] for k, i in es_refs]
    mot_s = [mot_by_key[k].sentences[i] for k, i in mot_refs]
    # single-ES-chapter blocks reuse the ES cache (same key/strings -> same hash)
    ve = (qa.embed_chapter(es_keys[0], es_s, "es", threads, batch_size) if len(es_keys) == 1
          else qa.embed_chapter(key, es_s, "esblk", threads, batch_size))
    vm = qa.embed_chapter(key, mot_s, "mot", threads, batch_size)
    rows = qa.align_chapter(ve, vm, qa.SEED)
    ensure_dir(out_dir)
    write_block_tsv(out_dir / f"{key}.tsv", rows, es_refs, mot_refs, es_by_key, mot_by_key)
    return rows


def yield_stats(pairs: list[dict], es) -> dict:
    """ES-sentence yield = ES sentences inside an aligned (n>=1, m>=1) pair / all ES sentences."""
    aligned = set()
    for p in pairs:
        if p["es_ids"] and p["en_ids"]:
            aligned.update(parse_ids(p["es_ids"]))
    tot = {c.key: len(c.sentences) for c in es}
    by_part = defaultdict(lambda: [0, 0])
    for c in es:
        by_part[c.part][1] += tot[c.key]
    for k, _ in aligned:
        by_part[k.split("_")[0]][0] += 1
    n_all = sum(tot.values())
    n_ex = sum(v for k, v in tot.items() if k not in EXCLUDE_ES_CHAPTERS)
    a_ex = sum(1 for k, _ in aligned if k not in EXCLUDE_ES_CHAPTERS)
    hist = Counter(qa.atype(p["es_ids"], p["en_ids"]) for p in pairs)
    return {"es_sentences": n_all, "es_aligned": len(aligned), "yield": round(len(aligned) / n_all, 4),
            "yield_excl_II_045": round(a_ex / n_ex, 4) if n_ex else None,
            "by_part": {k: {"aligned": a, "total": t, "yield": round(a / t, 4)} for k, (a, t) in sorted(by_part.items())},
            "pairs": len(pairs), "alignment_type_histogram": dict(sorted(hist.items(), key=lambda kv: -kv[1]))}


def read_pairs(keys: list[str], d: Path = SENT_DIR) -> list[dict]:
    out = []
    for k in keys:
        for r in qa.read_chapter_tsv(d / f"{k}.tsv"):
            out.append({**r, "block": k})
    return out


def stage_align(es, mot, cmap, threads, batch_size) -> dict:
    es_by_key = {c.key: c for c in es}
    mot_by_key = {c.key: c for c in mot}
    t0 = time.time()
    for i, b in enumerate(cmap["blocks"], 1):
        tc = time.time()
        rows = align_block(b["key"], b["es"], b["motteux"], es_by_key, mot_by_key, threads, batch_size)
        print(f"[{i}/{len(cmap['blocks'])}] {b['key']} es_ch={len(b['es'])} mot_ch={len(b['motteux'])} "
              f"pairs={len(rows)} {time.time() - tc:.1f}s (elapsed {time.time() - t0:.0f}s)", flush=True)
    pairs = read_pairs([b["key"] for b in cmap["blocks"]])
    ys = yield_stats(pairs, es)  # denominator = all 126 ES chapters (cut chapters count as unaligned)
    ys["seconds"] = round(time.time() - t0, 1)
    print("align:", json.dumps(ys), flush=True)
    return ys


# --------------------------------------------------------------------------
# word alignment
# --------------------------------------------------------------------------

LINK_COLS = ["es_chapter", "es_sent", "es_tok", "es_word", "en_word", "es_content", "en_content",
             "unit", "row", "i", "j"]


def tokenize_pairs(pairs: list[dict], es_by_key: dict) -> dict[str, list[dict]]:
    from quixote_wordalign import tokenize
    recs = defaultdict(list)
    for r_idx, p in enumerate(pairs):
        refs = parse_ids(p["es_ids"])
        if not refs or not p["en_ids"] or any(k in EXCLUDE_ES_CHAPTERS for k, _ in refs):
            continue
        es_text, es_tok = es_token_keys(refs, es_by_key)
        assert es_text == p["es_text"], (p["block"], p["es_ids"])
        recs[p["block"]].append({"row": p.get("row", r_idx), "es_ids": p["es_ids"], "en_ids": p["en_ids"],
                                 "es_text": es_text, "en_text": p["en_text"],
                                 "es_tok": es_tok, "en_tok": tokenize(p["en_text"])})
    return recs


def run_eflomal(recs: dict[str, list[dict]], tmp_dir: Path) -> dict:
    import eflomal
    from quixote_wordalign import grow_diag_final_and, parse_pharaoh
    order, src, trg = [], [], []
    for key, rs in recs.items():
        for ridx, rec in enumerate(rs):
            order.append((key, ridx))
            src.append(" ".join(t["lower"] for t in rec["es_tok"]) + "\n")
            trg.append(" ".join(t["lower"] for t in rec["en_tok"]) + "\n")
    fwd, rev = tmp_dir / "_eflomal_fwd.align", tmp_dir / "_eflomal_rev.align"
    t0 = time.time()
    eflomal.Aligner(model=3, n_samplers=3).align(src, trg, links_filename_fwd=str(fwd),
                                                  links_filename_rev=str(rev), quiet=True)
    dt = time.time() - t0
    fl, rl = fwd.read_text().splitlines(), rev.read_text().splitlines()
    assert len(fl) == len(order) == len(rl)
    links = defaultdict(dict)
    for (key, ridx), a, b in zip(order, fl, rl):
        rec = recs[key][ridx]
        links[key][ridx] = sorted(grow_diag_final_and(parse_pharaoh(a), parse_pharaoh(b),
                                                      len(rec["es_tok"]), len(rec["en_tok"])))
    fwd.unlink(missing_ok=True)
    rev.unlink(missing_ok=True)
    return {"links": links, "seconds": round(dt, 1), "n_pairs": len(order),
            "n_links": sum(len(v) for d in links.values() for v in d.values())}


def link_rows(recs, links, unit_of=lambda key, rec: key):
    from quixote_wordalign import is_content
    for key, rs in recs.items():
        for ridx, rec in enumerate(rs):
            for i, j in links[key].get(ridx, []):
                e, n = rec["es_tok"][i], rec["en_tok"][j]
                yield [e["es_chapter"], e["es_sent"], e["es_tok"], e["lower"], n["lower"],
                       int(is_content(e["lower"], "es")), int(is_content(n["lower"], "en")),
                       unit_of(key, rec), rec["row"], i, j]


def write_links_tsv(path: Path, rows) -> int:
    n = 0
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(LINK_COLS)
        for r in rows:
            w.writerow(r)
            n += 1
    return n


def ormsby_es_keyed(es_by_key: dict) -> tuple[dict, dict]:
    """Read tokens + eflomal links (read only) and re-key ES tokens by
    (chapter, sentence, token) so Ormsby and Motteux links join on ES tokens."""
    recs, links = {}, {}
    for p in sorted((WORD_ALIGN_DIR / "tokens").glob("*.json")):
        key = p.stem
        rs = json.loads(p.read_text(encoding="utf-8"))
        out = []
        for rec in rs:
            refs = [(key, int(i)) for i in rec["es_ids"].split(",")]
            es_text, es_tok = es_token_keys(refs, es_by_key)
            assert es_text == rec["es_text"] and len(es_tok) == len(rec["es_tok"]), (key, rec["row"])
            out.append({**rec, "es_tok": es_tok})
        recs[key] = out
        ef = json.loads((WORD_ALIGN_DIR / f"{key}.eflomal.json").read_text())
        links[key] = {d["row"]: [tuple(x) for x in d["links"]] for d in ef}
    # eflomal rows are indexed by record position (= enumerate order)
    return recs, links


def stage_wordalign(es, cmap) -> dict:
    es_by_key = {c.key: c for c in es}
    pairs = []
    for b in cmap["blocks"]:
        pairs += [{**p, "row": i} for i, p in enumerate(read_pairs([b["key"]]))]  # row = TSV row in block
    recs = tokenize_pairs(pairs, es_by_key)
    tok_dir = ensure_dir(WA_DIR / "tokens")
    for k, rs in recs.items():
        (tok_dir / f"{k}.json").write_text(json.dumps(rs, ensure_ascii=False), encoding="utf-8")
    ef = run_eflomal(recs, WA_DIR)
    for k, rs in recs.items():
        (WA_DIR / f"{k}.eflomal.json").write_text(
            json.dumps([{"row": ridx, "links": ef["links"][k].get(ridx, [])} for ridx in range(len(rs))]),
            encoding="utf-8")
    n_mot = write_links_tsv(WA_DIR / "links_es_keyed_motteux.tsv", link_rows(recs, ef["links"]))
    o_recs, o_links = ormsby_es_keyed(es_by_key)
    n_orm = write_links_tsv(WA_DIR / "links_es_keyed_ormsby.tsv", link_rows(o_recs, o_links))
    # coverage: ES content tokens linked in both translations
    def keyset(path):
        with open(path, encoding="utf-8") as f:
            return {(r["es_chapter"], r["es_sent"], r["es_tok"]) for r in csv.DictReader(f, delimiter="\t")
                    if r["es_content"] == "1" and r["en_content"] == "1"}
    km, ko = keyset(WA_DIR / "links_es_keyed_motteux.tsv"), keyset(WA_DIR / "links_es_keyed_ormsby.tsv")
    out = {"model": 3, "n_samplers": 3, "symmetrization": "grow-diag-final-and",
           "n_pairs": ef["n_pairs"], "n_links": ef["n_links"], "seconds": ef["seconds"],
           "links_tsv_motteux_rows": n_mot, "links_tsv_ormsby_rows": n_orm,
           "es_content_tokens_linked": {"motteux": len(km), "ormsby": len(ko), "both": len(km & ko)},
           "excluded_es_chapters": sorted(EXCLUDE_ES_CHAPTERS)}
    print("wordalign:", json.dumps(out), flush=True)
    return out


# --------------------------------------------------------------------------
# ENmod OOV (contract If-confound)
# --------------------------------------------------------------------------

def oov_stats(tokens: list[str], vocab, norm=None) -> dict:
    c = Counter(norm(t) if norm else t for t in tokens)
    c.pop("", None)
    n_tok = sum(c.values())
    oov_tok = sum(v for w, v in c.items() if w not in vocab)
    return {"tokens": n_tok, "types": len(c), "oov_token_rate": round(oov_tok / n_tok, 4) if n_tok else None,
            "oov_type_rate": round(sum(1 for w in c if w not in vocab) / len(c), 4) if c else None}


def stage_oov(mot, chapters=None) -> dict:
    from gensim.models import KeyedVectors
    from quixote_wordalign import tokenize
    import normalize as nz
    vocab = set(KeyedVectors.load(str(ENMOD_KV), mmap="r").key_to_index)
    sel = [c for c in mot if not chapters or c.key in chapters]
    mt = [t["lower"] for c in sel for s in c.sentences for t in tokenize(s)]
    es, en = qa.load_corpus()
    en_sel = en if not chapters else [c for c in en if c.key in {"I_001"}]
    ot = [t["lower"] for c in en_sel for s in c.sentences for t in tokenize(s)]

    def nfun(t):
        return nz.normalize_token(t, "en").split(" ")[0]

    out = {"model": str(ENMOD_KV.relative_to(REPO_ROOT)), "vocab": len(vocab),
           "motteux_raw": oov_stats(mt, vocab), "motteux_normalized": oov_stats(mt, vocab, nfun),
           "ormsby_raw": oov_stats(ot, vocab), "ormsby_normalized": oov_stats(ot, vocab, nfun),
           "note": "WORD_RE tokens lower-cased (apostrophe forms like sancho's count as OOV in both)"}
    print("oov:", json.dumps(out), flush=True)
    return out


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def stage_probe(es, mot, threads, batch_size) -> dict:
    t0 = time.time()
    es_by_key = {c.key: c for c in es}
    mot_by_key = {c.key: c for c in mot}
    d = OUT_ROOT / "probe"
    rows = align_block("PROBE_I_001", ["I_001"], ["M_001"], es_by_key, mot_by_key, threads, batch_size, out_dir=d)
    pairs = read_pairs(["PROBE_I_001"], d)
    ys = yield_stats(pairs, [es_by_key["I_001"]])
    ys["oov"] = stage_oov(mot, chapters={"M_001"})
    ys["seconds"] = round(time.time() - t0, 1)
    ys["n_rows"] = len(rows)
    (d / "probe.json").write_text(json.dumps(ys, indent=1) + "\n", encoding="utf-8")
    print("probe:", json.dumps(ys), flush=True)
    return ys


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["parse", "probe", "map", "align", "wordalign", "oov", "all"], default="all")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args(argv)
    t_start = time.time()
    mot = load_motteux()
    probs = check_motteux(mot)
    es = load_es()
    print(f"motteux chapters={len(mot)} sentences={sum(len(c.sentences) for c in mot)}; "
          f"es chapters={len(es)} sentences={sum(len(c.sentences) for c in es)}; problems={probs or 'none'}", flush=True)
    if probs:
        sys.exit("FATAL: " + "; ".join(probs))
    if args.stage == "parse":
        return
    if args.stage == "probe":
        stage_probe(es, mot, args.threads, args.batch_size)
        return
    meta = json.loads(MANIFEST_PATH.read_text()) if MANIFEST_PATH.exists() else {}
    if args.stage in ("map", "all"):
        stage_map(es, mot, args.threads, args.batch_size)
    cmap = json.loads(MAP_PATH.read_text(encoding="utf-8"))
    if args.stage in ("align", "all"):
        meta["sent_align"] = stage_align(es, mot, cmap, args.threads, args.batch_size)
    if args.stage in ("wordalign", "all"):
        meta["word_align"] = stage_wordalign(es, cmap)
    if args.stage in ("oov", "all"):
        meta["oov_enmod"] = stage_oov(mot)
    from importlib.metadata import version
    meta.update({
        "directive": "",
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": qa.git_head(),
        "script": "src/motteux_align.py", "argv": sys.argv, "interpreter": sys.executable,
        "sources": {"es": {"path": str(qa.ES_RAW.relative_to(REPO_ROOT)), "sha256": qa.sha256_file(qa.ES_RAW)},
                    "motteux": {"path": str(MOT_RAW.relative_to(REPO_ROOT)), "sha256": qa.sha256_file(MOT_RAW),
                                "raw_manifest": str(RAW_MANIFEST.relative_to(REPO_ROOT))}},
        "recipe": {"sentence": "unchanged (quixote_align: splitter, LaBSE overlaps 1..3, vecalign params, seed "
                               f"{qa.SEED}) run per chapter-block instead of per chapter (see chapter_map.json)",
                   "vecalign": {"alignment_max_size": qa.ALIGN_MAX_SIZE, **qa.VECALIGN_PARAMS},
                   "word": "unchanged (quixote_wordalign tokenize/WORD_RE lower, eflomal model=3 n_samplers=3, GDFA)",
                   "chapter_map": str(MAP_PATH.relative_to(REPO_ROOT))},
        "edition_caveat": "PG #35993 = 1846/1848 Burns 'revised for general reading' abridgment of Motteux "
                          "(96 chapters), not the Ozell revision; no other Motteux text on PG",
        "versions": {k: version(k) for k in ("vecalign", "sentence-transformers", "torch", "eflomal", "numpy")},
        "timings_total_s": round(time.time() - t_start, 1),
    })
    MANIFEST_PATH.write_text(json.dumps(meta, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"manifest -> {MANIFEST_PATH}; total {time.time() - t_start:.1f}s")


if __name__ == "__main__":
    main()
