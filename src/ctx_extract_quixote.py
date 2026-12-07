"""-- token-in-context extraction for the Quixote word-link pipeline
.

Inputs (all frozen upstream, none touched):
  data/quixote/sent_align/       chapter-anchored sentence pairs
  data/quixote/word_align/tokens/<chapter>.json   word tokens + char offsets
  data/quixote/word_align/<chapter>.eflomal.json  primary word links
  data/quixote/word_align/<chapter>.simalign.json secondary word links
II_045 excluded per the manifest (reordered episodes vs Ormsby).

Model: XLM-R-base only (models/hf/manifest.json pinned revision). 's text
also names XLM-R-large as a "robustness arm", but all-13-layer storage for
base alone on this corpus is ~6.6 GB (measured below); base+large would be
~15 GB, over the ">= 10 GB" storage note in next_steps.md . Large is
skipped and documented here, not silently dropped (see `storage_note` in the
manifest); the Controller can approve a raised budget if large is wanted.

Pooling: for every content-word link (`is_content`, reused verbatim so
's downstream filtering matches 's own stratification), the ES/EN
sentence is tokenized ONCE by the HF fast tokenizer with `return_offsets_mapping`,
run through the model, and the target word's vector = mean over the subword
positions whose char offsets overlap the word's [start,end) span (from 's
tokens/*.json), for EVERY layer (embeddings + 12 = 13), fp16. Context = just
the pair's own ES sentence / EN sentence (no wider window) -- literary prose
sentences here run long enough that a wider window was not needed and
would burn the storage/time budget for no stated benefit.

Layers: ALL 13 stored for dev AND test chapters (dev = odd chapters of Part I,
tokens/*.json `split` field, frozen by ). Storing all layers on test
too (not the dev-chosen-layer +/-1 window) is a deliberate choice: has not
run yet, so a test-time layer restriction would either
block on or risk leaking the dev-chosen layer to a differently-scoped
extraction; all-13-on-test costs ~4.9 GB (measured) which still fits the
budget alongside dev's ~1.6 GB. Documented in the manifest `layers_stored`.

Vectors dir: models/ctx/quixote/ (gitignored, separate from 's
models/ctx/era/ and any head-probe dir -- neither is read or written here).

Output:
  models/ctx/quixote/vectors/<chapter>.npz   es_keys,es_vecs,en_keys,en_vecs (fp16)
  data/quixote/ctx_vectors_index.tsv         one row per (chapter,row,es_id,en_id) link
  models/ctx/quixote/mean_{es,en}_dev.npy    per-layer mean vector, DEV tokens only
  models/ctx/quixote/manifest.json           model rev, pooling, layers, counts, sha256

Run, CPU only, per-chapter checkpoints:
  systemd-run --user --scope -p MemoryMax=16G -- nice -n 10 \
      "$NLP_CTX_PYTHON" -u src/ctx_extract_quixote.py extract --threads 16
  "$NLP_CTX_PYTHON" -u src/ctx_extract_quixote.py index
  "$NLP_CTX_PYTHON" -u src/ctx_extract_quixote.py sanity
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_QUIXOTE, MODELS, REPO_ROOT, ensure_dir  # noqa: E402
from quixote_wordalign import EXCLUDE_CHAPTERS, is_content  # noqa: E402

WA_DIR = DATA_QUIXOTE / "word_align"
TOK_DIR = WA_DIR / "tokens"
CTX_DIR = MODELS / "ctx" / "quixote"
VEC_DIR = CTX_DIR / "vectors"
INDEX_TSV = DATA_QUIXOTE / "ctx_vectors_index.tsv"
MANIFEST_PATH = CTX_DIR / "manifest.json"
HF_MANIFEST = MODELS / "hf" / "manifest.json"
HF_HOME = MODELS / "hf" / "cache"

MODEL_ID = "xlm-roberta-base"
N_LAYERS = 13
HIDDEN = 768
MAX_LEN = 256
SANITY_LAYER = 8  # SimAlign's reported best XLM-R-base layer (12.5 memo), informational only


# --------------------------------------------------------------------- utils
def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def _sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha_file(p: Path, buf: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def hf_revision(model_id: str) -> str:
    m = json.loads(HF_MANIFEST.read_text())
    for e in m["models"]:
        if e["id"] == model_id:
            return e["revision"]
    raise SystemExit(f"ABORT: {model_id} not pinned in {_rel(HF_MANIFEST)}")


def load_encoder():
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch
    from transformers import AutoModel, AutoTokenizer
    rev = hf_revision(MODEL_ID)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=rev, use_fast=True,
                                        cache_dir=HF_HOME / "hub")
    model = AutoModel.from_pretrained(MODEL_ID, revision=rev, cache_dir=HF_HOME / "hub",
                                       output_hidden_states=True)
    model.eval()
    return tok, model, rev, torch


def chapters() -> list[str]:
    return sorted(p.stem for p in TOK_DIR.glob("*.json") if p.stem not in EXCLUDE_CHAPTERS)


# ------------------------------------------------------- pooling (unit-tested)
def subword_span(offsets: list[tuple[int, int]], special_mask: list[int],
                  start: int, end: int) -> list[int]:
    """Indices of non-special subwords whose char span overlaps [start, end)."""
    out = []
    for i, ((s, e), sp) in enumerate(zip(offsets, special_mask)):
        if sp:
            continue
        if s == e:  # degenerate/pad offset on a non-special slot, skip defensively
            continue
        if s < end and e > start:
            out.append(i)
    return out


def pool_layers(hidden: np.ndarray, idx: list[int]) -> np.ndarray:
    """hidden: [L, seq_len, H] float32/16. Returns [L, H] mean over idx (>=1)."""
    if not idx:
        raise ValueError("empty subword span")
    return hidden[:, idx, :].mean(axis=1)


# --------------------------------------------------------------- link union
def chapter_links(chapter: str) -> tuple[list[dict], dict[int, dict]]:
    """Returns (rows, links_by_pos) where links_by_pos[pos] = {
    'links': set of (es_id,en_id) content-word links (union eflomal|simalign),
    'eflomal': set(...), 'simalign': set(...)}."""
    rows = json.loads((TOK_DIR / f"{chapter}.json").read_text(encoding="utf-8"))
    ef = json.loads((WA_DIR / f"{chapter}.eflomal.json").read_text())
    sa = json.loads((WA_DIR / f"{chapter}.simalign.json").read_text())
    ef_by_pos = {r["row"]: r["links"] for r in ef}
    sa_by_pos = {r["row"]: r["links"] for r in sa}
    out: dict[int, dict] = {}
    for pos, row in enumerate(rows):
        es_tok, en_tok = row["es_tok"], row["en_tok"]
        e_set = {(i, j) for i, j in ef_by_pos.get(pos, [])
                 if is_content(es_tok[i]["text"], "es") and is_content(en_tok[j]["text"], "en")}
        s_set = {(i, j) for i, j in sa_by_pos.get(pos, [])
                 if is_content(es_tok[i]["text"], "es") and is_content(en_tok[j]["text"], "en")}
        if e_set or s_set:
            out[pos] = {"links": e_set | s_set, "eflomal": e_set, "simalign": s_set}
    return rows, out


# --------------------------------------------------------------- extraction
def encode_batch(tok, model, torch, texts: list[str]):
    """Returns hidden [B, L, seq_len, H] float32, offsets [B][seq_len](s,e),
    special_mask [B][seq_len]."""
    enc = tok(texts, padding=True, truncation=True, max_length=MAX_LEN,
              return_offsets_mapping=True, return_special_tokens_mask=True,
              return_tensors="pt")
    offsets = enc.pop("offset_mapping").tolist()
    special = enc.pop("special_tokens_mask").tolist()
    with torch.inference_mode():
        out = model(**enc)
    hidden = torch.stack(out.hidden_states, dim=1).float().numpy()  # [B, L, seq_len, H]
    return hidden, offsets, special


def extract_chapter(tok, model, torch, chapter: str, batch: int) -> dict:
    out_path = VEC_DIR / f"{chapter}.npz"
    rows, links_by_pos = chapter_links(chapter)
    n_links_total = sum(len(v["links"]) for v in links_by_pos.values())
    if not links_by_pos:
        np.savez_compressed(out_path, es_keys=np.zeros(0, dtype=np.int64),
                             es_vecs=np.zeros((0, N_LAYERS, HIDDEN), dtype=np.float16),
                             en_keys=np.zeros(0, dtype=np.int64),
                             en_vecs=np.zeros((0, N_LAYERS, HIDDEN), dtype=np.float16))
        return dict(chapter=chapter, n_rows=len(rows), n_links=0, es_tokens=0, en_tokens=0, seconds=0.0)
    # unique token keys needed per side: key = pos * 10_000 + token_id
    need_es: dict[int, tuple[int, int]] = {}  # key -> (pos, token_id)
    need_en: dict[int, tuple[int, int]] = {}
    for pos, v in links_by_pos.items():
        for i, j in v["links"]:
            need_es[pos * 10_000 + i] = (pos, i)
            need_en[pos * 10_000 + j] = (pos, j)

    def run_side(side: str, need: dict[int, tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
        text_field, tok_field = (f"{side}_text", f"{side}_tok")
        positions = sorted({p for p, _ in need.values()})
        pos_text = {p: rows[p][text_field] for p in positions}
        # sort by text length for batching efficiency
        order = sorted(positions, key=lambda p: len(pos_text[p]))
        pos_hidden: dict[int, tuple[np.ndarray, list, list]] = {}
        for s in range(0, len(order), batch):
            chunk = order[s:s + batch]
            texts = [pos_text[p] for p in chunk]
            hidden, offsets, special = encode_batch(tok, model, torch, texts)
            for b, p in enumerate(chunk):
                pos_hidden[p] = (hidden[b], offsets[b], special[b])
        keys = sorted(need)
        vecs = np.zeros((len(keys), N_LAYERS, HIDDEN), dtype=np.float16)
        n_trunc = 0
        for k_i, key in enumerate(keys):
            p, tid = need[key]
            h, offs, spec = pos_hidden[p]
            tok_info = rows[p][tok_field][tid]
            idx = subword_span(offs, spec, tok_info["start"], tok_info["end"])
            if not idx:
                n_trunc += 1
                idx = list(range(1, min(2, h.shape[1])))  # fallback: shouldn't happen, flagged
            vecs[k_i] = pool_layers(h, idx).astype(np.float16)
        return np.array(keys, dtype=np.int64), vecs, n_trunc

    t0 = time.time()
    es_keys, es_vecs, es_trunc = run_side("es", need_es)
    en_keys, en_vecs, en_trunc = run_side("en", need_en)
    dt = time.time() - t0
    tmp = out_path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, es_keys=es_keys, es_vecs=es_vecs, en_keys=en_keys, en_vecs=en_vecs)
    os.replace(tmp, out_path)
    return dict(chapter=chapter, n_rows=len(rows), n_links=n_links_total,
                es_tokens=len(es_keys), en_tokens=len(en_keys),
                es_truncated=es_trunc, en_truncated=en_trunc, seconds=round(dt, 2))


def cmd_extract(args) -> None:
    tok, model, rev, torch = load_encoder()
    torch.set_num_threads(args.threads)
    chs = chapters()
    if args.chapters:
        chs = [c for c in chs if c in set(args.chapters)]
    stats = []
    t0 = time.time()
    for i, c in enumerate(chs):
        out_path = VEC_DIR / f"{c}.npz"
        if out_path.exists() and not args.force:
            print(f"[extract] {c}: exists, skip ({i + 1}/{len(chs)})")
            continue
        st = extract_chapter(tok, model, torch, c, batch=args.batch)
        stats.append(st)
        el = time.time() - t0
        print(f"[extract] {c}: rows={st['n_rows']} links={st['n_links']} "
              f"es_tok={st['es_tokens']} en_tok={st['en_tokens']} "
              f"{st['seconds']}s ({i + 1}/{len(chs)}, {el:.0f}s elapsed)", flush=True)
    (CTX_DIR / "extract_stats.jsonl").open("a").write(
        "".join(json.dumps(s) + "\n" for s in stats))
    print(f"[extract] done: {len(stats)} chapters processed in {time.time() - t0:.0f}s")


# --------------------------------------------------------------- index table
def word_freq_table() -> tuple[dict[str, int], dict[str, int]]:
    """Type frequency of every ES/EN word token (lowercased) across all chapters
    (not just linked ones) -- a corpus-wide frequency proxy for stratification."""
    from collections import Counter
    fes, fen = Counter(), Counter()
    for c in chapters():
        rows = json.loads((TOK_DIR / f"{c}.json").read_text(encoding="utf-8"))
        for r in rows:
            fes.update(t["lower"] for t in r["es_tok"])
            fen.update(t["lower"] for t in r["en_tok"])
    return dict(fes), dict(fen)


def cmd_index(args) -> None:
    fes, fen = word_freq_table()
    rows_out = []
    es_dev_vecs, en_dev_vecs = [], []
    for c in chapters():
        npz_path = VEC_DIR / f"{c}.npz"
        if not npz_path.exists():
            raise SystemExit(f"ABORT: {npz_path} missing -- run `extract` first")
        rows = json.loads((TOK_DIR / f"{c}.json").read_text(encoding="utf-8"))
        _, links_by_pos = chapter_links(c)
        z = np.load(npz_path)
        # decompress each array exactly once per chapter (NpzFile re-inflates
        # the whole compressed array on every __getitem__, so repeated access
        # inside the row loop below was ~samples x re-decompress -- fixed here)
        es_keys_arr, es_vecs_arr = z["es_keys"], z["es_vecs"]
        en_keys_arr, en_vecs_arr = z["en_keys"], z["en_vecs"]
        es_pos_of = {int(k): i for i, k in enumerate(es_keys_arr)}
        en_pos_of = {int(k): i for i, k in enumerate(en_keys_arr)}
        for pos, v in links_by_pos.items():
            row = rows[pos]
            split = row["split"]
            es_tok, en_tok = row["es_tok"], row["en_tok"]
            if split == "dev":
                for k in {pos * 10_000 + i for i, _ in v["links"]}:
                    es_dev_vecs.append(es_vecs_arr[es_pos_of[k]].astype(np.float32))
                for k in {pos * 10_000 + j for _, j in v["links"]}:
                    en_dev_vecs.append(en_vecs_arr[en_pos_of[k]].astype(np.float32))
            for i, j in sorted(v["links"]):
                es_w, en_w = es_tok[i], en_tok[j]
                rows_out.append(dict(
                    chapter=c, row=pos, split=split,
                    es_key=pos * 10_000 + i, en_key=pos * 10_000 + j,
                    es_word=es_w["text"], es_start=es_w["start"], es_end=es_w["end"],
                    en_word=en_w["text"], en_start=en_w["start"], en_end=en_w["end"],
                    eflomal=(i, j) in v["eflomal"], simalign=(i, j) in v["simalign"],
                    es_freq=fes.get(es_w["lower"], 0), en_freq=fen.get(en_w["lower"], 0)))
    cols = ["chapter", "row", "split", "es_key", "en_key", "es_word", "es_start", "es_end",
            "en_word", "en_start", "en_end", "eflomal", "simalign", "es_freq", "en_freq"]
    ensure_dir(INDEX_TSV.parent)
    with INDEX_TSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t")
        w.writeheader()
        w.writerows(rows_out)
    mean_es = np.mean(es_dev_vecs, axis=0) if es_dev_vecs else np.zeros((N_LAYERS, HIDDEN))
    mean_en = np.mean(en_dev_vecs, axis=0) if en_dev_vecs else np.zeros((N_LAYERS, HIDDEN))
    np.save(CTX_DIR / "mean_es_dev.npy", mean_es.astype(np.float32))
    np.save(CTX_DIR / "mean_en_dev.npy", mean_en.astype(np.float32))

    # ---- manifest
    n_dev = sum(1 for r in rows_out if r["split"] == "dev")
    n_test = len(rows_out) - n_dev
    n_eflomal = sum(1 for r in rows_out if r["eflomal"])
    n_simalign = sum(1 for r in rows_out if r["simalign"])
    n_both = sum(1 for r in rows_out if r["eflomal"] and r["simalign"])
    vec_files = sorted(VEC_DIR.glob("*.npz"))
    vec_bytes = sum(p.stat().st_size for p in vec_files)
    extract_stats = []
    sp = CTX_DIR / "extract_stats.jsonl"
    if sp.exists():
        extract_stats = [json.loads(l) for l in sp.read_text().splitlines()]
    n_trunc = sum(s.get("es_truncated", 0) + s.get("en_truncated", 0) for s in extract_stats)
    n_tok_total = sum(s.get("es_tokens", 0) + s.get("en_tokens", 0) for s in extract_stats)
    manifest = dict(
        directive="",
        created=datetime.now(timezone.utc).isoformat(),
        git_hash=_git("rev-parse", "HEAD"), git_dirty=bool(_git("status", "--porcelain")),
        script=_rel(Path(__file__)),
        model=dict(id=MODEL_ID, revision=hf_revision(MODEL_ID), hf_manifest=_rel(HF_MANIFEST)),
        xlmr_large="skipped -- base+large all-13-layer storage would be ~15 GB, over the "
                   "~10 GB note; base alone is ~6.6 GB (measured). Documented "
                   "choice, not silently dropped; large can be added if the budget is raised.",
        pooling=dict(method="mean of subword hidden states overlapping the word's "
                            "[start,end) char span (tokenizer offset_mapping), all 13 layers "
                            "(embeddings + 12), fp16 on disk",
                     context="each side embedded in its own sentence only (the pair's ES "
                             "sentence / EN sentence from data/quixote/sent_align, no wider "
                             "window)",
                     max_subword_len=MAX_LEN, n_truncation_fallbacks=n_trunc,
                     n_tokens_total=n_tok_total),
        layers_stored=dict(dev="all 13", test="all 13",
                           note="test stores all 13 layers, not a dev-chosen-layer window, "
                                "because runs after the extraction; "
                                "all-13 on both splits measured at ~6.6 GB total for XLM-R-base, "
                                "within the storage note -- see storage_estimate_gb below"),
        content_words_only=True,
        link_source="union of eflomal (primary) + simalign (secondary) content-word links; "
                    "eflomal/simalign booleans per link row in the index",
        excluded_chapters=sorted(EXCLUDE_CHAPTERS),
        counts=dict(n_chapters=len(chapters()), n_links=len(rows_out), n_links_dev=n_dev,
                   n_links_test=n_test, n_links_eflomal=n_eflomal, n_links_simalign=n_simalign,
                   n_links_both_aligners=n_both,
                   n_es_vectors=int(sum(len(np.load(p)["es_keys"]) for p in vec_files)),
                   n_en_vectors=int(sum(len(np.load(p)["en_keys"]) for p in vec_files))),
        storage_estimate_gb=dict(measured_vectors_dir=round(vec_bytes / 1e9, 3)),
        centering=dict(mean_es_dev="models/ctx/quixote/mean_es_dev.npy",
                      mean_en_dev="models/ctx/quixote/mean_en_dev.npy",
                      note="per-layer mean over DEV content-word link vectors only, for the drift step's "
                           "per-language centering; never computed from test"),
        index=dict(path=_rel(INDEX_TSV), sha256=_sha_file(INDEX_TSV), n_rows=len(rows_out)),
        interpreter=sys.executable)
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1))
    print(f"[index] {len(rows_out)} link rows -> {_rel(INDEX_TSV)}; manifest -> {_rel(MANIFEST_PATH)}")
    print(json.dumps(manifest["counts"], indent=1))


# --------------------------------------------------------------- sanity check
def unit(X: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def cmd_sanity(args) -> None:
    """Informational only (not a gate): mean cosine of linked ES-EN pairs vs
    random ES-EN pairs at SANITY_LAYER, on DEV rows only."""
    import random
    rng = random.Random(20260927)
    rows = list(csv.DictReader(open(INDEX_TSV), delimiter="\t"))
    dev_rows = [r for r in rows if r["split"] == "dev"]
    by_chapter: dict[str, list] = {}
    for r in dev_rows:
        by_chapter.setdefault(r["chapter"], []).append(r)
    linked_cos, random_cos = [], []
    for c, rs in by_chapter.items():
        z = np.load(VEC_DIR / f"{c}.npz")
        es_pos = {int(k): i for i, k in enumerate(z["es_keys"])}
        en_pos = {int(k): i for i, k in enumerate(z["en_keys"])}
        es_v = z["es_vecs"][:, SANITY_LAYER, :].astype(np.float32)
        en_v = z["en_vecs"][:, SANITY_LAYER, :].astype(np.float32)
        for r in rs:
            ei = es_pos[int(r["es_key"])]
            ej = en_pos[int(r["en_key"])]
            linked_cos.append(float((unit(es_v[ei:ei + 1]) @ unit(en_v[ej:ej + 1]).T)[0, 0]))
        n_en = len(z["en_keys"])
        for r in rs:
            ei = es_pos[int(r["es_key"])]
            ej = rng.randrange(n_en)
            random_cos.append(float((unit(es_v[ei:ei + 1]) @ unit(en_v[ej:ej + 1]).T)[0, 0]))
    result = dict(layer=SANITY_LAYER, n_pairs=len(linked_cos),
                  mean_cos_linked=round(float(np.mean(linked_cos)), 4),
                  mean_cos_random=round(float(np.mean(random_cos)), 4),
                  note="DEV rows only, informational -- not G-C3/G-C4")
    print(json.dumps(result, indent=1))
    (CTX_DIR / "sanity_dev.json").write_text(json.dumps(result, indent=1))


# --------------------------------------------------------------------- cli
def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    a = sp.add_parser("extract")
    a.add_argument("--threads", type=int, default=16)
    a.add_argument("--batch", type=int, default=32)
    a.add_argument("--force", action="store_true")
    a.add_argument("--chapters", nargs="*")
    sp.add_parser("index")
    sp.add_parser("sanity")
    args = p.parse_args(argv)
    ensure_dir(VEC_DIR)
    {"extract": cmd_extract, "index": cmd_index, "sanity": cmd_sanity}[args.cmd](args)


if __name__ == "__main__":
    main()
