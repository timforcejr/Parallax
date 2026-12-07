"""contextual verse-match lane (notebooks/16_xai_verse_match.ipynb).

Good pairs = true aligned verses (WEB-CUV, WEB-Hindi). Bad pairs = four negative
types, one per true verse, deterministic: adjacent, samebook_len, otherbook,
garbled. Frozen chapter-level dev/test split. Encoders: LaBSE (primary) and
XLM-R mean-pool (weaker, non-parallel-trained check). Plain-torch integrated
gradients + leave-one-token-out occlusion. No captum/shap.

Embedding step (GPU, run under a ledger claim):
    python src/xai_verse_match.py embed [--cpu]
Hindi track note: Hindi track frozen after NULL_AUDIT; anchor pilot
negative/inconclusive; descriptive only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
import zipfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402
from zh_verse_join import JoinError, load_join, parse_vpl, sha256_file, sort_key  # noqa: E402

SEED = "xai_v1"
NEG_TYPES = ["adjacent", "samebook_len", "otherbook", "garbled"]
HI_LABEL = "Hindi track frozen after NULL_AUDIT; anchor pilot negative/inconclusive; descriptive only."
ZH_DIR = REPO_ROOT / "data/bible/zh_bible_v1"
HI_DIR = REPO_ROOT / "data/bible/hi_full_v1"
CACHE_DIR = REPO_ROOT / "models/ctx/xai_verse_match_cache"
HF_HOME = REPO_ROOT / "models/hf/cache"
XLMR_LAYERS = [6, 8, 10, 12]
VARIANTS = ["labse_st", "labse_mean"] + [f"xlmr_L{l}" for l in XLMR_LAYERS]
ZH_SPLIT_PATH = ZH_DIR / "xai_splits.json"
DEV_PCT = 25


def _rng(*parts) -> random.Random:
    return random.Random(hashlib.sha256(":".join(map(str, [SEED, *parts])).encode()).hexdigest())


def chap_of(key: str) -> str:
    return key.rsplit(":", 1)[0]


def book_of(key: str) -> str:
    return key.split(" ")[0]


# ---------------------------------------------------------------- data

def zh_chapter_split(keys) -> dict:
    """Deterministic chapter-level dev/test split, frozen on first write."""
    chaps = sorted({chap_of(k) for k in keys}, key=lambda c: sort_key(c + ":0"))
    dev = [c for c in chaps if int(hashlib.sha256(f"{SEED}:split:{c}".encode()).hexdigest(), 16) % 100 < DEV_PCT]
    ds = set(dev)
    return {"schema": "zh_xai_splits.1", "rule": f"sha256('{SEED}:split:<book ch>') % 100 < {DEV_PCT} -> dev else test; chapter-level",
            "dev": dev, "test": [c for c in chaps if c not in ds]}


def load_zh_split(keys, path: Path = ZH_SPLIT_PATH) -> dict:
    new = zh_chapter_split(keys)
    if path.exists():
        old = json.loads(path.read_text(encoding="utf-8"))
        if old["dev"] != new["dev"] or old["test"] != new["test"]:
            raise JoinError("frozen zh chapter split no longer matches the join; refusing to rescore")
        return old
    new["join_manifest_sha256"] = sha256_file(ZH_DIR / "verse_join_manifest.json")
    path.write_text(json.dumps(new, indent=1) + "\n", encoding="utf-8")
    return new


def _hi_full_vpl() -> dict[str, str]:
    """Full Hindi verse list from the pinned archive (for adjacent/same-book targets)."""
    sm = json.loads((HI_DIR / "source_manifest.json").read_text(encoding="utf-8"))
    a = sm["source_archives"]["hi"]
    p = REPO_ROOT / a["path"]
    if sha256_file(p) != a["sha256"]:
        raise JoinError("Hindi archive sha256 mismatch")
    import tempfile
    with zipfile.ZipFile(p) as z, tempfile.TemporaryDirectory() as td:
        z.extract(a["member"], td)
        return parse_vpl(Path(td) / a["member"])


def _check_hi_inputs():
    sm = json.loads((HI_DIR / "source_manifest.json").read_text(encoding="utf-8"))
    for name, want in (("verses.json", sm["verses_sha256"]), ("splits.json", sm["splits_sha256"])):
        if sha256_file(HI_DIR / name) != want:
            raise JoinError(f"hi_full_v1/{name} sha256 mismatch vs source_manifest")


def load_lang(lang: str) -> dict:
    """Return {anchors: [{key,chap,en,tgt,split}], pool: {key: text} (canonical order)}."""
    if lang == "zh":
        join = load_join(ZH_DIR)
        sp = load_zh_split(list(join))
        smap = {c: "dev" for c in sp["dev"]} | {c: "test" for c in sp["test"]}
        anchors = [dict(key=k, chap=chap_of(k), en=v["en"], tgt=v["zh"], split=smap[chap_of(k)]) for k, v in join.items()]
        pool = {k: v["zh"] for k, v in join.items()}
    elif lang == "hi":
        _check_hi_inputs()
        verses = json.loads((HI_DIR / "verses.json").read_text(encoding="utf-8"))
        keys = json.loads((HI_DIR / "splits.json").read_text(encoding="utf-8"))["keys"]
        full = _hi_full_vpl()
        import unicodedata
        for k, v in verses.items():  # fail closed: the 5,120 selected rows equal the pinned source rows
            if unicodedata.normalize("NFC", full.get(k, "")) != unicodedata.normalize("NFC", v["hi"]):
                raise JoinError(f"hi verses.json row {k} differs from the pinned Hindi archive")
        anchors = []
        for split in ("dev", "test"):
            for k in keys[split]:
                anchors.append(dict(key=k, chap=chap_of(k), en=verses[k]["en"], tgt=verses[k]["hi"], split=split))
        pool = dict(sorted(full.items(), key=lambda kv: sort_key(kv[0])))
    else:
        raise ValueError(lang)
    return {"anchors": anchors, "pool": pool}


# ---------------------------------------------------------------- negatives

def garble(text: str, lang: str, vocab: list[str], key: str) -> str:
    """Replace 50% of tokens (characters for zh, whitespace words otherwise) from same-language vocab."""
    r = _rng("garble", key)
    toks = list(text) if lang == "zh" else text.split()
    n = len(toks)
    if n == 0:
        return text
    idx = r.sample(range(n), max(1, n // 2))
    for i in idx:
        toks[i] = vocab[r.randrange(len(vocab))]
    return ("" if lang == "zh" else " ").join(toks)


def make_negatives(anchors: list[dict], pool: dict[str, str], lang: str) -> list[dict]:
    """One negative per type per anchor. Each entry: {type: (key_or_None, text_or_None)}."""
    by_chap: dict[str, list[str]] = {}
    by_book: dict[str, list[str]] = {}
    for k in pool:
        by_chap.setdefault(chap_of(k), []).append(k)
        by_book.setdefault(book_of(k), []).append(k)
    all_keys = list(pool)
    lens = {k: len(t) for k, t in pool.items()}
    book_arr = {b: (np.array(ks), np.array([lens[k] for k in ks])) for b, ks in by_book.items()}
    vr = _rng("vocab")
    flat = []
    for k in vr.sample(all_keys, min(3000, len(all_keys))):
        flat.extend(list(pool[k]) if lang == "zh" else pool[k].split())
    out = []
    for a in anchors:
        k, c, b, t = a["key"], a["chap"], book_of(a["key"]), a["tgt"]
        res: dict[str, tuple] = {}
        ck = by_chap.get(c, [])
        i = ck.index(k) if k in ck else -1
        nb = None
        if i >= 0 and len(ck) > 1:
            nb = ck[i + 1] if i + 1 < len(ck) else ck[i - 1]
        res["adjacent"] = (nb, pool[nb]) if nb and pool[nb] != t else (None, None)
        keys_b, len_b = book_arr[b]
        ok = np.array([chap_of(x) != c for x in keys_b])
        if not ok.any():
            ok = np.array([x != k for x in keys_b])
        cand = np.flatnonzero(ok)
        same = np.array([pool[str(keys_b[j])] == t for j in cand])
        if same.any() and not same.all():  # fix: drop identical-text negatives
            cand = cand[~same]
        order = cand[np.argsort(np.abs(len_b[cand] - len(t)), kind="stable")][:10]
        pick = keys_b[order[_rng("sbl", k).randrange(len(order))]]
        res["samebook_len"] = (str(pick), pool[str(pick)])
        r = _rng("ob", k)
        while True:
            o = all_keys[r.randrange(len(all_keys))]
            if book_of(o) != b and pool[o] != t:
                break
        res["otherbook"] = (o, pool[o])
        res["garbled"] = (k, garble(t, lang, flat, k))
        out.append(res)
    return out


# ---------------------------------------------------------------- metrics

def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(pos > neg) + 0.5 P(tie), via ranks."""
    from scipy.stats import rankdata
    x = np.concatenate([pos, neg])
    r = rankdata(x)
    n1, n2 = len(pos), len(neg)
    return float((r[:n1].sum() - n1 * (n1 + 1) / 2) / (n1 * n2))


def win_rate(pos: np.ndarray, neg: np.ndarray) -> float:
    return float(np.mean((pos > neg) + 0.5 * (pos == neg)))


def chapter_bootstrap(pos, neg, chaps, B=1000, seed=0):
    """Chapter-level bootstrap of AUC and win rate; returns point + 95% percentile CIs."""
    pos, neg, chaps = np.asarray(pos), np.asarray(neg), np.asarray(chaps)
    uniq, inv = np.unique(chaps, return_inverse=True)
    rows = [np.flatnonzero(inv == i) for i in range(len(uniq))]
    rng = np.random.default_rng(seed)
    a, w = [], []
    for _ in range(B):
        sel = rng.integers(0, len(uniq), len(uniq))
        ix = np.concatenate([rows[i] for i in sel])
        a.append(auc(pos[ix], neg[ix]))
        w.append(win_rate(pos[ix], neg[ix]))
    return dict(auc=auc(pos, neg), auc_lo=float(np.percentile(a, 2.5)), auc_hi=float(np.percentile(a, 97.5)),
                win=win_rate(pos, neg), win_lo=float(np.percentile(w, 2.5)), win_hi=float(np.percentile(w, 97.5)),
                n=int(len(pos)), n_chapters=int(len(uniq)))


# ---------------------------------------------------------------- embeddings cache

def gather_texts(langs=("zh", "hi")) -> tuple[list[str], dict]:
    """All distinct strings to embed: anchor EN/target, pool targets, garbled."""
    texts: dict[str, int] = {}
    data = {}

    def add(t):
        if t not in texts:
            texts[t] = len(texts)
    for lang in langs:
        d = load_lang(lang)
        d["negs"] = make_negatives(d["anchors"], d["pool"], lang)
        data[lang] = d
        for a in d["anchors"]:
            add(a["en"]); add(a["tgt"])
        for t in d["pool"].values():
            add(t)
        for n in d["negs"]:
            add(n["garbled"][1])
    return list(texts), data


def _hf_env():
    os.environ.setdefault("HF_HOME", str(HF_HOME))
    os.environ.setdefault("HF_HUB_OFFLINE", "1")


def embed_all(texts: list[str], device: str, batch=96, max_len=128) -> dict[str, np.ndarray]:
    """Return {variant: float16 [N, d] L2-normalised}. Peak VRAM kept small (batch + fp16)."""
    import torch
    import torch.nn.functional as F
    from sentence_transformers import SentenceTransformer
    from transformers import AutoModel, AutoTokenizer
    _hf_env()
    if device.startswith("cuda"):
        tot = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        torch.cuda.set_per_process_memory_fraction(min(0.99, 3.6 / tot))
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    out: dict[str, np.ndarray] = {}

    def run(name_list, fwd):
        bufs = {n: np.zeros((len(texts), d), dtype=np.float16) for n, d in name_list}
        for s in range(0, len(order), batch):
            ix = order[s:s + batch]
            res = fwd([texts[i] for i in ix])
            for n, v in res.items():
                bufs[n][ix] = v.float().cpu().numpy().astype(np.float16)
            if (s // batch) % 100 == 0:
                print(f"  {s}/{len(order)}", flush=True)
        return bufs

    st = SentenceTransformer("sentence-transformers/LaBSE", cache_folder=str(HF_HOME / "hub"), device=device).eval()
    st.max_seq_length = max_len
    tok = st.tokenizer

    @torch.no_grad()
    def labse(batch_t):
        enc = tok(batch_t, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            hs = st[0].auto_model(**enc).last_hidden_state
        hs = hs.float(); m = enc["attention_mask"]
        feats = {"token_embeddings": hs, "attention_mask": m}
        for mod in list(st)[1:]:
            feats = mod(feats)
        mean = (hs * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        return {"labse_st": feats["sentence_embedding"], "labse_mean": F.normalize(mean, dim=-1)}
    print("LaBSE", flush=True)
    out.update(run([("labse_st", 768), ("labse_mean", 768)], labse))
    # sanity: the manual forward equals SentenceTransformer.encode
    chk = st.encode(texts[:8], normalize_embeddings=True)
    gap = float(np.abs(chk - out["labse_st"][:8].astype(np.float32)).max())
    print("LaBSE manual-vs-encode max abs diff", gap, flush=True)
    assert gap < 5e-2, gap
    del st
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    tk = AutoTokenizer.from_pretrained("xlm-roberta-base", cache_dir=str(HF_HOME / "hub"))
    xm = AutoModel.from_pretrained("xlm-roberta-base", cache_dir=str(HF_HOME / "hub")).to(device).eval()

    @torch.no_grad()
    def xlmr(batch_t):
        enc = tk(batch_t, padding=True, truncation=True, max_length=max_len, return_tensors="pt").to(device)
        with torch.autocast("cuda", dtype=torch.float16, enabled=device.startswith("cuda")):
            hs = xm(**enc, output_hidden_states=True).hidden_states
        m = enc["attention_mask"][..., None].float()
        return {f"xlmr_L{l}": F.normalize((hs[l].float() * m).sum(1) / m.sum(1), dim=-1) for l in XLMR_LAYERS}
    print("XLM-R", flush=True)
    out.update(run([(f"xlmr_L{l}", 768) for l in XLMR_LAYERS], xlmr))
    return out


def cache_paths():
    return CACHE_DIR / "texts.json", CACHE_DIR / "manifest.json"


def build_cache(device: str) -> dict:
    import time
    t0 = time.time()
    texts, _ = gather_texts()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    embs = embed_all(texts, device)
    files = {}
    for v, arr in embs.items():
        p = CACHE_DIR / f"{v}.npy"
        np.save(p, arr)
        files[p.name] = sha256_file(p)
    tp, mp = cache_paths()
    tp.write_text(json.dumps(texts, ensure_ascii=False), encoding="utf-8")  # local only (CUV text)
    man = {"schema": "xai_verse_match_cache.1", "n_texts": len(texts), "texts_sha256": sha256_file(tp),
           "embedding_sha256": files, "device": device, "seconds": round(time.time() - t0, 1),
           "models": {"labse": "sentence-transformers/LaBSE", "xlmr": "xlm-roberta-base"},
           "max_len": 128, "note": "no verse text in this manifest; texts.json is local (CUV, #14)"}
    mp.write_text(json.dumps(man, indent=2, sort_keys=True) + "\n")
    return man


class Cache:
    """Loads cached embeddings; fail closed on hash mismatch."""

    def __init__(self):
        tp, mp = cache_paths()
        man = json.loads(mp.read_text())
        if sha256_file(tp) != man["texts_sha256"]:
            raise JoinError("embedding cache texts.json hash mismatch")
        self.texts = json.loads(tp.read_text(encoding="utf-8"))
        self.idx = {t: i for i, t in enumerate(self.texts)}
        self.emb = {}
        for v in VARIANTS:
            p = CACHE_DIR / f"{v}.npy"
            if sha256_file(p) != man["embedding_sha256"][p.name]:
                raise JoinError(f"embedding cache {p.name} hash mismatch")
            a = np.load(p).astype(np.float32)
            self.emb[v] = a / np.linalg.norm(a, axis=1, keepdims=True).clip(1e-9)
        self.manifest = man

    def vec(self, variant, text):
        return self.emb[variant][self.idx[text]]


def score_table(lang: str, d: dict, cache: Cache, variant: str) -> dict:
    """Per-anchor cosine of EN with its true target and with each negative (NaN if absent)."""
    E = cache.emb[variant]
    ix = cache.idx
    en = np.array([ix[a["en"]] for a in d["anchors"]])
    good = np.einsum("ij,ij->i", E[en], E[[ix[a["tgt"]] for a in d["anchors"]]])
    neg = {}
    for t in NEG_TYPES:
        s = np.full(len(en), np.nan)
        for i, n in enumerate(d["negs"]):
            if n[t][1] is not None:
                s[i] = float(E[en[i]] @ E[ix[n[t][1]]])
        neg[t] = s
    return {"good": good, "neg": neg}


def evaluate(lang, d, cache, variant, split, B=1000):
    st = score_table(lang, d, cache, variant)
    sel = np.array([a["split"] == split for a in d["anchors"]])
    chaps = np.array([a["chap"] for a in d["anchors"]])
    rows = []
    for t in NEG_TYPES:
        ok = sel & ~np.isnan(st["neg"][t])
        r = chapter_bootstrap(st["good"][ok], st["neg"][t][ok], chaps[ok], B=B) if B else \
            dict(auc=auc(st["good"][ok], st["neg"][t][ok]), win=win_rate(st["good"][ok], st["neg"][t][ok]), n=int(ok.sum()))
        rows.append(dict(lang=lang, variant=variant, split=split, neg_type=t, **r))
    return rows, st


# ---------------------------------------------------------------- static (hi only)

def hi_static_vectors(texts_by_side: dict[str, list[str]]):
    from gensim.models import KeyedVectors
    hi = KeyedVectors.load(str(REPO_ROOT / "models/hi/himod/full.kv"), mmap="r")
    en = KeyedVectors.load(str(REPO_ROOT / "models/era/enmod/full.kv"), mmap="r")
    with np.load(REPO_ROOT / "models/align/W_himod_to_enmod.npz", allow_pickle=False) as z:
        W = z["W"]

    def vec(text, kv, M=None):
        ws = [w for w in re.findall(r"[\wऀ-ॿ]+", text.lower()) if w in kv]
        if not ws:
            return None
        v = np.mean([kv[w] for w in ws], axis=0)
        v = v @ M if M is not None else v
        return v / (np.linalg.norm(v) + 1e-9)
    return {"en": lambda t: vec(t, en), "hi": lambda t: vec(t, hi, W)}


def hi_static_eval(d, split="test", B=500):
    f = hi_static_vectors({})
    A = d["anchors"]
    cv = {}

    def v(side, t):
        if (side, t) not in cv:
            cv[(side, t)] = f[side](t)
        return cv[(side, t)]
    chaps = np.array([a["chap"] for a in A])
    sel = np.array([a["split"] == split for a in A])
    good = np.full(len(A), np.nan)
    neg = {t: np.full(len(A), np.nan) for t in NEG_TYPES}
    for i, a in enumerate(A):
        if not sel[i]:
            continue
        e = v("en", a["en"]); h = v("hi", a["tgt"])
        if e is None or h is None:
            continue
        good[i] = e @ h
        for t in NEG_TYPES:
            txt = d["negs"][i][t][1]
            x = v("hi", txt) if txt else None
            if x is not None:
                neg[t][i] = e @ x
    rows = []
    for t in NEG_TYPES:
        ok = sel & ~np.isnan(good) & ~np.isnan(neg[t])
        r = chapter_bootstrap(good[ok], neg[t][ok], chaps[ok], B=B)
        rows.append(dict(lang="hi", variant="static_himod_mean", split=split, neg_type=t, **r))
    return rows


# ---------------------------------------------------------------- attribution (plain torch)

class LabseAttr:
    """LaBSE with a path from word-embedding outputs to the sentence vector."""

    def __init__(self, device="cpu"):
        import torch
        from sentence_transformers import SentenceTransformer
        _hf_env()
        self.st = SentenceTransformer("sentence-transformers/LaBSE", cache_folder=str(HF_HOME / "hub"), device=device).eval()
        for p in self.st.parameters():
            p.requires_grad_(False)
        self.bert = self.st[0].auto_model
        self.tok = self.st.tokenizer
        self.device = device
        self.emb = self.bert.get_input_embeddings()

    def encode_ids(self, ids, mask):
        return self.from_embeds(self.emb(ids), mask)

    def from_embeds(self, x, mask):
        hs = self.bert(inputs_embeds=x, attention_mask=mask).last_hidden_state
        feats = {"token_embeddings": hs, "attention_mask": mask}
        for mod in list(self.st)[1:]:
            feats = mod(feats)
        return feats["sentence_embedding"]

    def tokenise(self, text, max_len=128):
        enc = self.tok(text, truncation=True, max_length=max_len, return_tensors="pt")
        return enc["input_ids"].to(self.device), enc["attention_mask"].to(self.device)

    def tokens(self, ids):
        return self.tok.convert_ids_to_tokens(ids[0].tolist())


def _cos(a, b):
    import torch.nn.functional as F
    return (F.normalize(a, dim=-1) * F.normalize(b, dim=-1)).sum(-1)


def integrated_gradients(m: LabseAttr, text_a: str, text_b: str, steps=32):
    """IG of cos(enc(a), enc(b)) wrt both token-embedding sequences, baseline = [PAD] embeddings
    (CLS/SEP kept). Joint path alpha in [0,1] on both sides; midpoint rule.
    Returns tokens/attributions per side, f(x), f(baseline), completeness gap."""
    import torch
    ia, ma = m.tokenise(text_a); ib, mb = m.tokenise(text_b)
    pad = m.emb(torch.tensor([[m.tok.pad_token_id]], device=m.device))

    def base(ids):
        x = m.emb(ids).detach()
        b = pad.expand_as(x).clone()
        b[:, 0] = x[:, 0]; b[:, -1] = x[:, -1]
        return x, b
    xa, ba = base(ia); xb, bb = base(ib)
    ga = torch.zeros_like(xa); gb = torch.zeros_like(xb)
    for s in range(steps):
        al = (s + 0.5) / steps
        pa = (ba + al * (xa - ba)).requires_grad_(True)
        pb = (bb + al * (xb - bb)).requires_grad_(True)
        f = _cos(m.from_embeds(pa, ma), m.from_embeds(pb, mb)).sum()
        f.backward()
        ga += pa.grad / steps; gb += pb.grad / steps
    with torch.no_grad():
        fx = float(_cos(m.from_embeds(xa, ma), m.from_embeds(xb, mb)))
        f0 = float(_cos(m.from_embeds(ba, ma), m.from_embeds(bb, mb)))
    aa = ((xa - ba) * ga).sum(-1)[0].detach().numpy()
    ab = ((xb - bb) * gb).sum(-1)[0].detach().numpy()
    return dict(tok_a=m.tokens(ia), tok_b=m.tokens(ib), ig_a=aa, ig_b=ab, f=fx, f_base=f0,
                gap=float(aa.sum() + ab.sum() - (fx - f0)))


def occlusion(m: LabseAttr, text_a: str, text_b: str):
    """Leave-one-token-out: f(full) minus f with that (non-special) token dropped."""
    import torch
    ia, ma = m.tokenise(text_a); ib, mb = m.tokenise(text_b)
    with torch.no_grad():
        ea, eb = m.encode_ids(ia, ma), m.encode_ids(ib, mb)
        f = float(_cos(ea, eb))

        def side(ids, mask, other):
            out = np.zeros(ids.shape[1])
            n = ids.shape[1]
            keep = [torch.tensor([[j for j in range(n) if j != i]], device=m.device) for i in range(1, n - 1)]
            for i, kx in zip(range(1, n - 1), keep):
                e = m.encode_ids(ids[:, kx[0]], mask[:, kx[0]])
                out[i] = f - float(_cos(e, other))
            return out
        oa = side(ia, ma, eb); ob = side(ib, mb, ea)
    return dict(occ_a=oa[1:-1], occ_b=ob[1:-1], f=f)   # non-special wordpieces only



# ---------------------------------------------------------------- outputs, provenance, validation

def select_attr_pairs(d: dict, n_good=2) -> list[dict]:
    """Deterministic test-split pairs for attribution: 2 good + adjacent, garbled, otherbook bad."""
    A = d["anchors"]
    cand = [i for i, a in enumerate(A) if a["split"] == "test" and 8 <= len(a["en"].split()) <= 20 and len(a["tgt"]) >= 8]
    cand.sort(key=lambda i: hashlib.sha256(f"{SEED}:attr:{A[i]['key']}".encode()).hexdigest())
    g = cand[:n_good]
    out = [dict(kind="good", key=A[i]["key"], en=A[i]["en"], tgt=A[i]["tgt"]) for i in g]
    for t, i in (("adjacent", g[0]), ("garbled", g[1]), ("otherbook", g[0])):
        k, txt = d["negs"][i][t]
        out.append(dict(kind=f"bad:{t}", key=A[i]["key"], neg_key=k, en=A[i]["en"], tgt=txt))
    return out


def write_provenance(csv_path: Path, inputs: list[Path], extra: dict) -> Path:
    import subprocess
    import platform
    import torch
    import sentence_transformers
    import transformers

    def git(*a):
        return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
    prov = {"embeddings": [{"path": str(p.relative_to(REPO_ROOT)), "mtime": p.stat().st_mtime, "sha256": sha256_file(p)}
                           for p in inputs if p.exists()],
            "corpus_roots": ["data/bible/zh_bible_v1/verse_join.json (local, CUV)", "data/bible/hi_full_v1/verses.json",
                             "data/bible/hi_full_v1/splits.json", "data/bible/zh_bible_v1/xai_splits.json"],
            "seed_dictionary": [], "git_hash": git("rev-parse", "HEAD"), "git_dirty": bool(git("status", "--porcelain")),
            "eval_script": "notebooks/16_xai_verse_match.ipynb + src/xai_verse_match.py",
            "argv": sys.argv, "interpreter": sys.executable, "torch": torch.__version__,
            "transformers": transformers.__version__, "sentence_transformers": sentence_transformers.__version__,
            "python": platform.python_version(), "output_sha256": sha256_file(csv_path),
            "extra": {"variant_tag": "contextual-verse-match (not A/B/C)", **extra}}
    sp = csv_path.with_suffix(".provenance.json")
    sp.write_text(json.dumps(prov, indent=2, default=str) + "\n")
    return sp


def validate_outputs(auc_csv: Path, scores_csv: Path, data: dict) -> dict:
    """Fail-closed re-read of the written CSVs and sidecars."""
    import pandas as pd
    a = pd.read_csv(auc_csv); s = pd.read_csv(scores_csv)
    need_a = {"lang", "variant", "split", "neg_type", "auc", "auc_lo", "auc_hi", "win", "win_lo", "win_hi", "n", "n_chapters"}
    if not need_a <= set(a.columns):
        raise JoinError(f"auc csv columns missing: {need_a - set(a.columns)}")
    if set(a.split) != {"test"} or set(a.neg_type) != set(NEG_TYPES):
        raise JoinError("auc csv must be test split only with all four negative types")
    if a[["auc", "auc_lo", "auc_hi", "win"]].isna().any().any():
        raise JoinError("NaN in auc csv")
    for lang, d in data.items():
        ks = {x["key"] for x in d["anchors"] if x["split"] == "test"}
        got = set(s[(s.lang == lang)].key)
        if got != ks:
            raise JoinError(f"scores csv key set for {lang} differs from the frozen test split")
        if s[(s.lang == lang)].good.isna().any():
            raise JoinError("NaN good score")
    for p in (auc_csv, scores_csv):
        sc = json.loads(p.with_suffix(".provenance.json").read_text())
        if sc["output_sha256"] != sha256_file(p):
            raise JoinError(f"sidecar sha256 stale for {p.name}")
    return {"auc_rows": len(a), "score_rows": len(s)}


# ---------------------------------------------------------------- CLI

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["embed"])
    ap.add_argument("--cpu", action="store_true")
    a = ap.parse_args()
    import torch
    dev = "cpu" if a.cpu or not torch.cuda.is_available() else "cuda"
    man = build_cache(dev)
    print(json.dumps({k: man[k] for k in ("n_texts", "device", "seconds")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
