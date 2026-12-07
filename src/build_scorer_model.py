"""build and validate the vocab-pruned int8 LaBSE for the in-browser scorer (stage 1, no page wiring).

Route: Source = the pinned local
sentence-transformers/LaBSE snapshot (quixote_align.get_model, the offline path src/examples_view.py uses);
no download. Graph = BERT -> CLS token -> Dense(768,768,tanh) -> L2 normalise (the sentence-transformers
LaBSE modules 0-3), exported as one ONNX with output `sentence_embedding`, so cosine = dot of two outputs,
the same quantity as examples_view.labse_cosines.

Keep-set (old token ids): specials; every single-character token (bare and ##); every token made only of
CJK / Devanagari / punctuation-symbol characters; every token used by the top-K English word types of
data/clean/enwiki.vocab.tsv in lower, Capitalised (and top-20k UPPER) form plus the top word types of the
hi/zh vocab files (safety margin of common subwords); every token of every example sentence. WordPiece is
greedy longest-match, so any text whose original tokens all lie in the keep-set tokenises identically;
other words fall back to shorter kept pieces, and only characters absent from the keep-set become [UNK].

FIDELITY GATE: pruned int8 model via onnxruntime CPU vs the
baseline 10x9 per language): PASS iff max |delta| < 0.01 AND Good5/Bad5 per language unchanged.

  nice -n 19 taskset -c 0-7 $NLP_PYTHON -u src/build_scorer_model.py            # build + gate
  nice -n 19 taskset -c 0-7 $NLP_PYTHON -u src/build_scorer_model.py --skip-build   # gate only
  ... --node-bench demo/scorer_src/node_bench.json   # merge a src/bench_scorer_node.mjs result into the report
CPU only, <=8 threads.
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "RAYON_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
os.environ["CUDA_VISIBLE_DEVICES"] = ""                       # CPU only

import argparse
import csv
import hashlib
import itertools
import json
import shutil
import time
import unicodedata
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402
import provstamp  # noqa: E402,F401  (process-start code stamp)

OUT_DIR = REPO_ROOT / "demo" / "scorer_src"
REPORT = REPO_ROOT / "outputs" / "eval" / "scorer_int8_fidelity.json"
SRC_DIR = "examples_for_review"
SITE_DIR = "demo/site/examples_view"
EN_VOCAB = "data/clean/enwiki.vocab.tsv"
EXTRA_VOCABS = ("data/clean/hiwiki.vocab.tsv", "data/clean/zhmod.vocab.tsv")
EN_TOP_K = 100_000
EN_UPPER_K = 20_000
EXTRA_TOP_K = 50_000
OPSET = 17          # legacy TorchScript exporter; ORT-web 1.22 (bundled in transformers.js 3.8.1) supports it
GATE_MAX_ABS = 0.01
SPECIALS = ("[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]")
TEXT_KEYS = ("english", "translation", "hindi", "chinese")


# ---------------------------------------------------------------- helpers (pure)
def sha256_file(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def char_class(ch):
    o = ord(ch)
    if 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF or 0x20000 <= o <= 0x2FFFF or 0xF900 <= o <= 0xFAFF:
        return "cjk"
    if 0x3000 <= o <= 0x303F or 0xFF00 <= o <= 0xFFEF:
        return "cjk_punct"
    if 0x0900 <= o <= 0x097F or 0xA8E0 <= o <= 0xA8FF or 0x1CD0 <= o <= 0x1CFF:
        return "devanagari"
    if o in (0x200C, 0x200D):
        return "zwj"
    if o < 0x80:
        return "ascii"
    if unicodedata.category(ch)[0] in "PSZ":
        return "punct_symbol"
    return "other"


SCRIPT_KEEP = {"cjk", "cjk_punct", "devanagari", "zwj", "punct_symbol"}


def strip_prefix(tok):
    return tok[2:] if tok.startswith("##") and len(tok) > 2 else tok


def script_reason(tok):
    """Reason a vocab token is kept by script rule alone, or None."""
    if tok in SPECIALS:
        return "special"
    s = strip_prefix(tok)
    if len(s) == 1:
        return "single_char"
    if s and all(char_class(c) in SCRIPT_KEEP for c in s):
        return "script"
    return None


def collect_example_texts(root=REPO_ROOT):
    """"""
    import examples_view as ev
    texts = set()
    for p in sorted((Path(root) / SRC_DIR).glob("*.csv")):
        with open(p, encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                texts.update(v for k, v in r.items() if k in TEXT_KEYS and v)

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k in TEXT_KEYS and isinstance(v, str) and v:
                    texts.add(v)
                elif k not in ("points", "layouts"):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    for p in sorted((Path(root) / SITE_DIR).glob("*.json")):
        walk(json.loads(p.read_text(encoding="utf-8")))
    for a in ev.CONTRIB_HI:
        texts.update([a["hindi"], a["english"]])
    return sorted(texts)


def read_vocab_words(path, k):
    out = []
    with open(path, encoding="utf-8") as f:
        for line in itertools.islice(f, k):
            w = line.rstrip("\n").split("\t")[0]
            if w:
                out.append(w)
    return out


def build_keep_set(vocab, tok, example_texts, en_words, extra_words, en_upper_k=EN_UPPER_K):
    """vocab: token -> old id. tok: original `tokenizers.Tokenizer`. Returns (sorted old ids, reason counts)."""
    reason = {}
    for t, i in vocab.items():
        r = script_reason(t)
        if r:
            reason[i] = r

    def add(strings, why):
        for e in tok.encode_batch(list(strings), add_special_tokens=False):
            for i in e.ids:
                reason.setdefault(i, why)
    add(example_texts, "examples")
    add(en_words + [w.capitalize() for w in en_words] + [w.upper() for w in en_words[:en_upper_k]], "en_vocab")
    add(extra_words, "hi_zh_vocab")
    counts = {}
    for r in reason.values():
        counts[r] = counts.get(r, 0) + 1
    return sorted(reason), counts


def prune_tokenizer_json(tj, keep_old_ids):
    """Return a new tokenizer.json dict whose WordPiece vocab is keep_old_ids remapped to 0..n-1 (old order)."""
    inv = {i: t for t, i in tj["model"]["vocab"].items()}
    new_vocab = {inv[o]: n for n, o in enumerate(keep_old_ids)}
    out = json.loads(json.dumps(tj))
    out["model"]["vocab"] = new_vocab
    for a in out.get("added_tokens", []):
        a["id"] = new_vocab[a["content"]]
    pp = out.get("post_processor") or {}
    for name, st in (pp.get("special_tokens") or {}).items():
        st["ids"] = [new_vocab[t] for t in st["tokens"]]
    return out, new_vocab


def tokenizer_identity(orig, pruned, keep_old_ids, texts):
    """Per text: (original ids all kept, pruned ids mapped back == original ids, n_unk_pruned)."""
    k = np.asarray(keep_old_ids)
    keep = set(keep_old_ids)
    unk_new = pruned.token_to_id("[UNK]")
    res = []
    for eo, ep in zip(orig.encode_batch(texts), pruned.encode_batch(texts)):
        back = [int(k[i]) for i in ep.ids]
        res.append((all(i in keep for i in eo.ids), back == list(eo.ids), sum(1 for i in ep.ids if i == unk_new)))
    return res


def spearman(a, b):
    from scipy.stats import spearmanr
    return float(spearmanr(a, b).statistic)


def gate_from_report(rep):
    """Recompute the pre-registered verdict from a report dict (also used by tests)."""
    max_abs = max(abs(p["cos_int8"] - p["cos_ref"]) for p in rep["pairs"])
    picks_same = all(v["good5_same"] and v["bad5_same"] for v in rep["picks"].values())
    return dict(max_abs_delta=max_abs, picks_unchanged=picks_same,
                verdict="PASS" if (max_abs < GATE_MAX_ABS and picks_same) else "FAIL")


# ---------------------------------------------------------------- model build
def snapshot_dir():
    import quixote_align as qa
    return qa.HF_HOME / "hub" / "models--sentence-transformers--LaBSE" / "snapshots" / qa.labse_revision()


class _Scorer:
    """Built lazily so importing this module (tests) does not import torch."""

    @staticmethod
    def make(st_model, keep_old_ids):
        import copy
        import torch
        from torch import nn
        bert = copy.deepcopy(st_model[0].auto_model).eval()
        W = bert.embeddings.word_embeddings.weight.data
        emb = nn.Embedding(len(keep_old_ids), W.shape[1], padding_idx=0)
        emb.weight.data = W[torch.as_tensor(keep_old_ids)].clone()
        bert.embeddings.word_embeddings = emb
        bert.config.vocab_size = len(keep_old_ids)
        bert.pooler = None
        if hasattr(bert, "set_attn_implementation"):
            bert.set_attn_implementation("eager")
        else:
            bert.config._attn_implementation = "eager"
        dense = copy.deepcopy(st_model[2]).eval()

        class Scorer(nn.Module):
            def __init__(self):
                super().__init__()
                self.bert, self.dense = bert, dense

            def forward(self, input_ids, attention_mask, token_type_ids):
                h = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                              token_type_ids=token_type_ids).last_hidden_state
                v = self.dense({"sentence_embedding": h[:, 0]})["sentence_embedding"]
                return torch.nn.functional.normalize(v, p=2, dim=1)
        return Scorer().eval()


def build(out_dir, keep_old_ids, tj, threads):
    import torch
    import quixote_align as qa
    from onnxruntime.quantization import QuantType, quantize_dynamic
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    snap = snapshot_dir()
    new_tj, new_vocab = prune_tokenizer_json(tj, keep_old_ids)
    (out_dir / "tokenizer.json").write_text(json.dumps(new_tj, ensure_ascii=False), encoding="utf-8")
    inv = {i: t for t, i in new_vocab.items()}
    (out_dir / "vocab.txt").write_text("".join(inv[i] + "\n" for i in range(len(inv))), encoding="utf-8")
    for f in ("tokenizer_config.json", "special_tokens_map.json"):
        shutil.copyfile(snap / f, out_dir / f)
    cfg = json.loads((snap / "config.json").read_text())
    cfg.update(vocab_size=len(keep_old_ids), pad_token_id=new_vocab["[PAD]"])
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (out_dir / "keep_ids.json").write_text(json.dumps(keep_old_ids), encoding="utf-8")

    torch.set_num_threads(threads)
    model = _Scorer.make(qa.get_model(threads), keep_old_ids)
    ids = torch.tensor([[new_vocab["[CLS]"], 5, 6, new_vocab["[SEP]"]]])
    fp32 = out_dir / "model_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(model, (ids, torch.ones_like(ids), torch.zeros_like(ids)), str(fp32), dynamo=False,
                          opset_version=OPSET, input_names=["input_ids", "attention_mask", "token_type_ids"],
                          output_names=["sentence_embedding"], do_constant_folding=True,
                          dynamic_axes={n: {0: "batch", 1: "seq"} for n in
                                        ("input_ids", "attention_mask", "token_type_ids")} |
                          {"sentence_embedding": {0: "batch"}})
    int8 = out_dir / "model_int8.onnx"
    quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, per_channel=False, reduce_range=False)
    # transformers.js 3.x looks for onnx/model_quantized.onnx (dtype q8) under the model dir
    (out_dir / "onnx").mkdir(exist_ok=True)
    shutil.copyfile(int8, out_dir / "onnx" / "model_quantized.onnx")
    return fp32, int8


# ---------------------------------------------------------------- fidelity
def ort_encoder(model_path, tok, threads):
    import onnxruntime as ort
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(model_path), so, providers=["CPUExecutionProvider"])

    def enc(texts):
        out = []
        for t in texts:                                   # one at a time: no padding effects
            e = tok.encode(t)
            assert len(e.ids) <= 512
            a = np.asarray([e.ids], dtype=np.int64)
            out.append(sess.run(None, {"input_ids": a, "attention_mask": np.ones_like(a),
                                       "token_type_ids": np.zeros_like(a)})[0][0])
        return np.asarray(out, dtype=np.float64)
    return enc


def build_pairs(root=REPO_ROOT):
    """Every scored pair with its stored offline fp32 cosine where one is stored per pair."""
    import examples_view as ev
    pairs, stored_rank, stored_base = [], {}, {}
    for lang in ("zh", "hi"):
        doc = json.loads((Path(root) / SITE_DIR / f"examples_en_{lang}.json").read_text(encoding="utf-8"))
        stored_rank[lang] = doc["ranking"]
        by_id = {e["id"]: e for e in doc["examples"]}
        rows = ev.read_rows(lang, root)
        for r in rows:
            pairs.append(dict(group=f"ranked_{lang}", id=r["id"], en=r["english"], tr=r["translation"],
                              label=r["label_intended"], cos_stored=by_id[r["id"]]["cosine"]))
        feel = json.loads((Path(root) / SITE_DIR / f"feel_{lang}.json").read_text(encoding="utf-8"))
        fcos = {x["id"]: x["cosine"] for x in feel["rows"]}
        with open(Path(root) / SRC_DIR / f"examples_feel_{lang}.csv", encoding="utf-8-sig", newline="") as f:
            for r in csv.DictReader(f):
                pairs.append(dict(group=f"feel_{lang}", id=r["id"], en=r["english"], tr=r["translation"],
                                  label=r["label_intended"], cos_stored=fcos.get(r["id"])))
        good = [r for r in rows if r["label_intended"] == "good"]
        for i, a in enumerate(good):
            for j, b in enumerate(good):
                if i != j:
                    pairs.append(dict(group=f"baseline_{lang}", id=f"{a['id']}|{b['id']}", en=a["english"],
                                      tr=b["translation"], label="random", cos_stored=None))
        stored_base[lang] = json.loads((Path(root) / SITE_DIR / f"baseline_{lang}.json")
                                       .read_text(encoding="utf-8"))["baseline_cosines"]
    for a in ev.CONTRIB_HI:
        pairs.append(dict(group="contrib_hi", id=a["id"], en=a["english"], tr=a["hindi"], label="illustrative",
                          cos_stored=None))
    return pairs, stored_rank, stored_base


def cosines(enc, pairs):
    texts = sorted({p["en"] for p in pairs} | {p["tr"] for p in pairs})
    V = dict(zip(texts, enc(texts)))
    return [float(V[p["en"]] @ V[p["tr"]]) for p in pairs], len(texts)


def fidelity(out_dir, orig_tok, pruned_tok, keep_old_ids, threads):
    import examples_view as ev
    import quixote_align as qa
    pairs, stored_rank, stored_base = build_pairs()
    m = qa.get_model(threads)

    def st_enc(texts):
        return m.encode(texts, normalize_embeddings=True, batch_size=16, convert_to_numpy=True).astype(np.float64)
    fresh, n_texts = cosines(st_enc, pairs)
    t0 = time.time()
    c8, _ = cosines(ort_encoder(Path(out_dir) / "model_int8.onnx", pruned_tok, threads), pairs)
    sec_per_sent_ort = (time.time() - t0) / n_texts
    c32, _ = cosines(ort_encoder(Path(out_dir) / "model_fp32.onnx", pruned_tok, threads), pairs)
    recs = []
    for p, f, a, b in zip(pairs, fresh, c8, c32):
        ref = p["cos_stored"] if p["cos_stored"] is not None else f
        recs.append(dict(group=p["group"], id=p["id"], label=p["label"],
                         ref_source="stored" if p["cos_stored"] is not None else "offline_fp32_recomputed",
                         cos_ref=round(ref, 6), cos_fp32_fresh=round(f, 6), cos_int8=round(a, 6),
                         cos_pruned_fp32=round(b, 6)))
    # sanity: fresh offline fp32 reproduces the stored numbers
    stored_check = max(abs(r["cos_fp32_fresh"] - r["cos_ref"]) for r in recs if r["ref_source"] == "stored")
    base_check = max(max(abs(x - y) for x, y in zip(sorted(r["cos_fp32_fresh"] for r in recs
                                                            if r["group"] == f"baseline_{lang}"), stored_base[lang]))
                     for lang in ("zh", "hi"))
    picks = {}
    for lang in ("zh", "hi"):
        rows = [dict(id=r["id"], label_intended=r["label"]) for r in recs if r["group"] == f"ranked_{lang}"]
        new = ev.rank_pair(rows, {r["id"]: r["cos_int8"] for r in recs if r["group"] == f"ranked_{lang}"})
        old = stored_rank[lang]
        picks[lang] = dict(good5_same=new["good5"] == old["good5"], bad5_same=new["bad5"] == old["bad5"],
                           good5_set_same=set(new["good5"]) == set(old["good5"]),
                           bad5_set_same=set(new["bad5"]) == set(old["bad5"]),
                           n_bad_above_median_good_ref=old["n_bad_above_median_good"],
                           n_bad_above_median_good_int8=new["n_bad_above_median_good"],
                           median_good_cosine_ref=old["median_good_cosine"],
                           median_good_cosine_int8=round(new["median_good_cosine"], 6))
    d8 = np.abs([r["cos_int8"] - r["cos_ref"] for r in recs])
    d32 = np.abs([r["cos_pruned_fp32"] - r["cos_ref"] for r in recs])
    groups = {}
    for g in sorted({r["group"] for r in recs}):
        rr = [r for r in recs if r["group"] == g]
        dd = np.abs([r["cos_int8"] - r["cos_ref"] for r in rr])
        groups[g] = dict(n=len(rr), max_abs_delta=float(dd.max()), mean_abs_delta=float(dd.mean()),
                         spearman=spearman([r["cos_ref"] for r in rr], [r["cos_int8"] for r in rr]))
    base_int8 = {}
    for lang in ("zh", "hi"):
        v = np.asarray([r["cos_int8"] for r in recs if r["group"] == f"baseline_{lang}"])
        base_int8[lang] = dict(p95=float(np.percentile(v, 95)), median=float(np.median(v)), mean=float(v.mean()),
                               p95_ref=float(np.percentile(stored_base[lang], 95)))
    texts = collect_example_texts()
    ident = tokenizer_identity(orig_tok, pruned_tok, keep_old_ids, texts)
    rep = dict(pairs=recs, picks=picks, groups=groups, random_pair_band_int8=base_int8,
               summary=dict(n_pairs=len(recs), n_unique_sentences=n_texts,
                            max_abs_delta=float(d8.max()), mean_abs_delta=float(d8.mean()),
                            spearman_all=spearman([r["cos_ref"] for r in recs], [r["cos_int8"] for r in recs]),
                            pruned_fp32_max_abs_delta=float(d32.max()),
                            pruned_fp32_mean_abs_delta=float(d32.mean()),
                            fresh_vs_stored_max_abs=float(stored_check),
                            fresh_vs_stored_baseline_sorted_max_abs=float(base_check),
                            python_ort_int8_sec_per_sentence=round(sec_per_sent_ort, 4),
                            python_ort_threads=threads),
               example_tokenisation=dict(n_texts=len(texts), all_ids_kept=sum(a for a, _, _ in ident),
                                         identical=sum(b for _, b, _ in ident),
                                         n_unk=sum(c for _, _, c in ident)))
    rep["gate"] = gate_from_report(rep)
    return rep


def sample_identity(orig_tok, pruned_tok, keep_old_ids, n=2000, seed=0):
    """Tokenizer identity on sampled EN word types beyond the keep budget and hi/zh corpus lines."""
    rng = np.random.default_rng(seed)
    out = {}
    words = read_vocab_words(REPO_ROOT / EN_VOCAB, 1_000_000)[EN_TOP_K:]
    s = [words[i] for i in rng.choice(len(words), n, replace=False)]
    s = s[: n // 2] + [w.capitalize() for w in s[n // 2:]]
    for name, texts in (("en_words_rank_100k_1M", s),
                        ("hiwiki_lines", _sample_lines(REPO_ROOT / "data/clean/hiwiki.txt", n, rng)),
                        ("zhmod_lines", _sample_lines(REPO_ROOT / "data/clean/zhmod.txt", n, rng))):
        r = tokenizer_identity(orig_tok, pruned_tok, keep_old_ids, texts)
        n_in = sum(a for a, _, _ in r)
        out[name] = dict(n=len(r), n_in_keepset=n_in,
                         identical_given_in_keepset=sum(1 for a, b, _ in r if a and b),
                         identical=sum(b for _, b, _ in r), texts_with_unk=sum(1 for *_, c in r if c))
    return out


def _sample_lines(path, n, rng, max_chars=300):
    if not Path(path).exists():
        return []
    size = Path(path).stat().st_size
    out = []
    with open(path, "rb") as f:
        for off in sorted(rng.integers(0, max(size - 4096, 1), n)):
            f.seek(int(off))
            f.readline()
            line = f.readline().decode("utf-8", "ignore").strip()[:max_chars]
            if line:
                out.append(line)
    return out


# ---------------------------------------------------------------- main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(OUT_DIR))
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--node-bench", default=None, help="JSON written by src/bench_scorer_node.mjs to merge")
    ap.add_argument("--node-time", default=None, help="/usr/bin/time -v stderr of the node run (peak RSS)")
    ap.add_argument("--diag", default=None, help="post-hoc diagnostics JSON (held-out, not gated) to attach")
    ap.add_argument("--vendor-dist", default=str(OUT_DIR / "vendor_src" / "package" / "dist"))
    a = ap.parse_args(argv)
    from tokenizers import Tokenizer
    import quixote_align as qa
    t_start = time.time()
    snap = snapshot_dir()
    tj = json.loads((snap / "tokenizer.json").read_text(encoding="utf-8"))
    orig = Tokenizer.from_file(str(snap / "tokenizer.json"))
    texts = collect_example_texts()
    en_words = read_vocab_words(REPO_ROOT / EN_VOCAB, EN_TOP_K)
    extra = [w for p in EXTRA_VOCABS for w in read_vocab_words(REPO_ROOT / p, EXTRA_TOP_K)]
    keep, reasons = build_keep_set(tj["model"]["vocab"], orig, texts, en_words, extra)
    out = Path(a.out)
    if not a.skip_build:
        build(out, keep, tj, a.threads)
    else:
        assert json.loads((out / "keep_ids.json").read_text()) == keep, "keep-set changed; rebuild"
    pruned = Tokenizer.from_file(str(out / "tokenizer.json"))
    rep = fidelity(out, orig, pruned, keep, a.threads)
    rep["tokenizer_sample_identity"] = sample_identity(orig, pruned, keep)
    rep["keep_set"] = dict(n_kept=len(keep), n_original=len(tj["model"]["vocab"]), first_reason_counts=reasons,
                           en_top_k=EN_TOP_K, en_upper_k=EN_UPPER_K, extra_top_k=EXTRA_TOP_K,
                           sha256_keep_ids=hashlib.sha256(json.dumps(keep).encode()).hexdigest())
    mb = lambda p: round(Path(p).stat().st_size / 1e6, 3)
    dist = Path(a.vendor_dist)
    ship = {"model_int8.onnx": out / "model_int8.onnx", "tokenizer.json": out / "tokenizer.json",
            "tokenizer_config.json": out / "tokenizer_config.json", "config.json": out / "config.json",
            "transformers.min.js": dist / "transformers.min.js",
            "ort-wasm-simd-threaded.jsep.wasm": dist / "ort-wasm-simd-threaded.jsep.wasm",
            "ort-wasm-simd-threaded.jsep.mjs": dist / "ort-wasm-simd-threaded.jsep.mjs"}
    rep["sizes_mb"] = dict({k: mb(v) for k, v in ship.items()}, model_fp32_onnx=mb(out / "model_fp32.onnx"),
                           total_shipped=round(sum(mb(v) for v in ship.values()), 3))
    rep["artifact_sha256"] = {k: sha256_file(v) for k, v in ship.items()}
    if a.node_bench:
        nb = json.loads(Path(a.node_bench).read_text())
        by_id = {(r["group"], r["id"]): r for r in rep["pairs"]}
        diffs = [abs(x["cos"] - by_id[(x["group"], x["id"])]["cos_int8"]) for x in nb.get("pairs", [])]
        nb["max_abs_vs_python_ort_int8"] = max(diffs) if diffs else None
        nb.pop("pairs", None)
        if a.node_time:
            for line in Path(a.node_time).read_text().splitlines():
                if "Maximum resident set size" in line:
                    nb["peak_rss_mb_time_v"] = round(int(line.split(":")[-1]) / 1024, 1)
        rep["node_transformers_js"] = nb
    if a.diag:
        rep["post_hoc_diagnostics"] = json.loads(Path(a.diag).read_text())
    # pairs carry ids only (no sentence text) -- the report stays text-free
    import onnx
    import onnxruntime
    import tokenizers
    import torch
    import transformers
    import sentence_transformers
    inputs = {EN_VOCAB: sha256_file(REPO_ROOT / EN_VOCAB)}
    inputs.update({p: sha256_file(REPO_ROOT / p) for p in EXTRA_VOCABS})
    for p in sorted((REPO_ROOT / SRC_DIR).glob("*.csv")):
        inputs[str(p.relative_to(REPO_ROOT))] = sha256_file(p)
    for p in sorted((REPO_ROOT / SITE_DIR).glob("*.json")):
        inputs[str(p.relative_to(REPO_ROOT))] = sha256_file(p)
    inputs["labse/model.safetensors"] = sha256_file(snap / "model.safetensors")
    inputs["labse/2_Dense/model.safetensors"] = sha256_file(snap / "2_Dense" / "model.safetensors")
    inputs["labse/tokenizer.json"] = sha256_file(snap / "tokenizer.json")
    inputs["transformers-3.8.1.tgz"] = sha256_file(OUT_DIR / "dl" / "transformers-3.8.1.tgz") \
        if (OUT_DIR / "dl" / "transformers-3.8.1.tgz").exists() else None
    rep["meta"] = dict(labse_id=qa.LABSE_ID, labse_revision=qa.labse_revision(), opset=OPSET,
                       quantization="onnxruntime quantize_dynamic QInt8, per_tensor, reduce_range=False",
                       pooling="CLS -> Dense(768,768,tanh) -> L2 normalise (sentence-transformers LaBSE 0-3)",
                       gate_rule=f"max |delta| < {GATE_MAX_ABS} AND Good5/Bad5 unchanged per language",
                       seconds=round(time.time() - t_start, 1))
    rp = Path(a.report)
    rp.parent.mkdir(parents=True, exist_ok=True)
    rp.write_text(json.dumps(rep, indent=1, sort_keys=True, ensure_ascii=True), encoding="utf-8")
    sc = dict(artifact=rp.name, script="src/build_scorer_model.py",
              code_sha256=sha256_file(Path(__file__)), command=" ".join([sys.executable] + sys.argv),
              date=time.strftime("%Y-%m-%dT%H:%M:%S%z"), gate_verdict=rep["gate"]["verdict"],
              versions=dict(python=sys.version.split()[0], numpy=np.__version__, onnx=onnx.__version__,
                            onnxruntime=onnxruntime.__version__, torch=torch.__version__,
                            transformers=transformers.__version__,
                            sentence_transformers=sentence_transformers.__version__,
                            tokenizers=tokenizers.__version__, transformers_js="3.8.1"),
              inputs=inputs, outputs={rp.name: sha256_file(rp)}, **provstamp.start_stamp())
    Path(str(rp) + ".provenance.json").write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
    s = rep["summary"]
    print(f"gate {rep['gate']['verdict']} max|d|={s['max_abs_delta']:.5f} mean|d|={s['mean_abs_delta']:.5f} "
          f"rho={s['spearman_all']:.4f} kept={len(keep)} model={rep['sizes_mb']['model_int8.onnx']}MB "
          f"ship={rep['sizes_mb']['total_shipped']}MB")


if __name__ == "__main__":
    main()
