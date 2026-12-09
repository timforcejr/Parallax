"""Examples view data -- LaBSE cosine ranking + four 3-D layouts (PCA3 / autoencoder / t-SNE / UMAP).

Inputs (only): examples_for_review/examples_en_{zh,hi}.csv, the frozen 300-d static
spaces (src/langdiff.py pins), and LaBSE (CPU). Output: one JSON per pair + a `.provenance.json` sidecar.
Descriptive only: the rows are LLM-written and were reviewed by native speakers.

Pre-registered ranking rule ( section 3, frozen before any
cosine was computed): score = LaBSE cosine(EN, translation) in the original 768-d space; Good 5 = the 5
intended-good rows with the HIGHEST cosine; Bad 5 = the 5 intended-bad rows with the LOWEST cosine; ties by id;
one disclosed statistic = number of bad rows (of 10) scoring above the median of the 10 good rows. No re-picking.

Sentence marker in the 3-D frame = unit mean of its content-word vectors (300-d); it is NOT the LaBSE vector and
cosine is never read off the picture. Not run by the Coder:
  nice -n 19 $NLP_PYTHON src/examples_view.py --out demo/site/examples_view
"""
from __future__ import annotations

import os
import sys

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")          # CPU only

import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402

# native speakers reviewed every example sentence (about.html), so no shipped label may say
# "pending native-speaker review". OLD_LABELS maps every superseded label to its replacement; `--relabel DIR` rewrites
# already-built JSON + sidecars in place (labels only, every number byte-identical), so no layout is recomputed.
LABEL = "native-speaker reviewed"
BASELINE_LABEL = "LLM-written sentences, native-speaker reviewed"
OLD_LABELS = {"illustrative, pending native-speaker review": LABEL,
              "illustrative, LLM-written sentences": BASELINE_LABEL}
RELABEL_NOTE = "label text only; native speakers reviewed every example sentence"
# the rendered reading note (`note_en`) drops the word "unsure"
# in its prefix forms ("unsure: ", "unsure, ", "unsure "); every other character of the note is kept. The source CSV is never
# edited; the `unsure` data field of feel_*.json is computed from the raw note and stays as is (not rendered).
UNSURE_RE = re.compile(r"\b[Uu]nsure(?:: |, | )")
NOTE_EN_RE = re.compile(r'("note_en":\s?")((?:[^"\\]|\\.)*)(")')
# the contributed group's note lost its label suffix (relabel left "(lost vowel signs). native-speaker reviewed").
CONTRIB_NOTE_TAIL = ("(lost vowel signs). " + LABEL, "(lost vowel signs).")
DISPLAY_NOTE = ("reading notes drop the word 'unsure' and the 6 notes left as fragments "
                "are reworded as plain sentences (NOTE_REWRITES); contributed note tail fixed; text only")
# deleting "unsure" left 6 notes as fragments; each tail is reworded into a plain sentence with the same
# fact and no doubt framing. Applied after UNSURE_RE, anchored at the end of the note, ASCII patterns (native-script words are
NOTE_REWRITES = (
    (re.compile(r"; whether (\S+) or (\S+) fits 'village square' better\.$"), r"; both \1 and \2 can render 'village square'."),  # hi-g04
    (re.compile(r"; if a reviewer prefers another idiom\.$"), "; other idioms would also fit."),                                    # hi-g07
    (re.compile(r"; which cousin term( \([^)]*\))? is best, but the tense is the error\.$"),
     r"; the error is the tense, not the choice of cousin term\1."),                                                               # hi-b06, zh-b06
    (re.compile(r"; gender of (\S+) \(([^)]*)\)\.$"), r"; speakers differ on the gender of \1 (\2)."),                             # hi-f04
    (re.compile(r"; may be more neutral for younger speakers\.$"), "; for younger speakers it is more neutral."),                  # zh-f02
)
CAVEATS = [
    "The 3-D picture is a layout, not a score.",
    "Cosine comes from the original LaBSE space and is never read off the picture.",
    "t-SNE and UMAP distort global distances and depend on the seed (the seed spread is shown).",
    "The autoencoder layout is a trained projection.",
    "The view shows where meaning moved, not a judgement of the translation.",
]
REVIEWERS = {"zh": "native speaker", "hi": "native speaker"}
SRC_DIR = "examples_for_review"
CSV_NAME = {"zh": "examples_en_zh.csv", "hi": "examples_en_hi.csv"}
N_PICK = 5
K_NBR = 10
SKIP_TOP = 100                     # content word = in-vocab, not among the 100 most frequent words of its space
AE_SEED, AE_EPOCHS = 0, 200
TSNE_PERPLEXITY, TSNE_SEEDS = 15, (0, 1, 2)
UMAP_NEIGHBORS, UMAP_MIN_DIST, UMAP_SEEDS = 15, 0.1, (0, 1, 2)
SHOWN_SEED = 0
METHODS = ("pca3", "autoencoder", "tsne", "umap")
DECIMALS = 4

# Separate group: not ranked, not scored, direction unconfirmed. (d) dropped (lost vowel signs,
# no original available; the report dropped it in 36d4e0b); DROPPED_CONTRIB removes it from already-built JSON.
CONTRIB_HI = [
    dict(id="hi-contrib-a", hindi="उसने मेरी नाक में दम कर दिया है", english="He has gone on my nose"),
    dict(id="hi-contrib-b", hindi="मैं कोई आम आदमी नहीं हूँ", english="I am not a mango man"),
    dict(id="hi-contrib-c", hindi="मैं स्टोर करने के लिए जाने की जरूरत है", english="I need to go to the store"),
]
CONTRIB_NOTE = "Verbatim, native-supplied 2026-12-03; unranked, not scored, direction unconfirmed."
# contributed rows removed from built JSON by `--drop-contrib DIR` (letter suffix, so both the source ids hi-contrib-* and the
# scrubbed display ids hi-contrib-* match), and the note sentence that described the dropped row. Contributed rows are outside
# every ranked statistic, so nothing else in the document changes.
DROPPED_CONTRIB = ("d",)
DROPPED_NOTE_TAIL = "; (d) may be a paste artifact (lost vowel signs)."
DROP_NOTE = ("contributed row (d) dropped (lost vowel signs, no original available); "
             "unranked, so no ranked number changes")
CONTRIB_KEYS = ("contributed", "contributed")


# ---------------------------------------------------------------- ranking (pure)
def rank_pair(rows, cos):
    """rows: dicts with id, label_intended. cos: id -> float. Returns the frozen-rule selection and statistic."""
    good = [r for r in rows if r["label_intended"] == "good"]
    bad = [r for r in rows if r["label_intended"] == "bad"]
    good_sorted = sorted(good, key=lambda r: (-cos[r["id"]], r["id"]))
    bad_sorted = sorted(bad, key=lambda r: (cos[r["id"]], r["id"]))
    med = float(np.median([cos[r["id"]] for r in good])) if good else float("nan")
    n_above = sum(1 for r in bad if cos[r["id"]] > med)
    return dict(
        good5=[r["id"] for r in good_sorted[:N_PICK]],
        bad5=[r["id"] for r in bad_sorted[:N_PICK]],
        median_good_cosine=med,
        n_bad_above_median_good=n_above,
        n_bad=len(bad), n_good=len(good),
        mean_good_cosine=float(np.mean([cos[r["id"]] for r in good])) if good else float("nan"),
        mean_bad_cosine=float(np.mean([cos[r["id"]] for r in bad])) if bad else float("nan"),
    )


def read_rows(pair, root=REPO_ROOT):
    p = Path(root) / SRC_DIR / CSV_NAME[pair]
    with open(p, encoding="utf-8-sig", newline="") as f:
        return [dict(r) for r in csv.DictReader(f)]


# ---------------------------------------------------------------- spaces / words
def unit(X):
    X = np.asarray(X, dtype=np.float64)
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


class Space:
    """Aligned unit vectors (top VOCAB_N words) of one language in the frozen 300-d space."""

    def __init__(self, words, X):
        self.words = list(words)
        self.X = unit(X)
        self.idx = {w: i for i, w in enumerate(self.words)}

    def neighbours(self, i, k=K_NBR):
        s = self.X @ self.X[i]
        s[i] = -np.inf
        order = np.lexsort((np.arange(len(s)), -s))[:k]      # deterministic ties
        return [int(j) for j in order]


def load_spaces(lang, root=REPO_ROOT):
    import langdiff
    from gensim.models import KeyedVectors
    cfg = langdiff.LANGS[lang]
    pins = {k: v for k, v in langdiff.PINS.items()
            if k in (langdiff.EN_KV, langdiff.EN_NPY, cfg["kv"], cfg["kv"] + ".vectors.npy", cfg["W"])}
    langdiff.verify_inputs(pins, Path(root))
    en = KeyedVectors.load(str(Path(root) / langdiff.EN_KV), mmap="r")
    kv = KeyedVectors.load(str(Path(root) / cfg["kv"]), mmap="r")
    W = langdiff._load_w(Path(root) / cfg["W"])
    n = langdiff.VOCAB_N
    sp_en = Space(en.index_to_key[:n], np.asarray(en.vectors[:n]))
    sp_l = Space(kv.index_to_key[:n], unit(np.asarray(kv.vectors[:n])) @ W)
    return sp_en, sp_l, pins


def tokens(text, lang):
    if lang == "zh":
        import jieba
        toks = jieba.lcut(text)
    elif lang == "hi":
        toks = [w.strip("।,.;:!?\"'()[]-") for w in text.split()]
    else:
        toks = re.findall(r"[^\W\d_]+(?:'[^\W\d_]+)?", text.lower())
    return [t for t in toks if t]


def content_words(text, lang, space):
    out = []
    for t in tokens(text, lang):
        i = space.idx.get(t)
        if i is not None and i >= SKIP_TOP and i not in out:
            out.append(i)
    return out


# ---------------------------------------------------------------- layouts
def _canon(Y):
    Y = np.asarray(Y, dtype=np.float64)
    Y = Y - Y.mean(0)
    s = np.abs(Y).max()
    Y = Y / (s if s > 0 else 1.0)
    for k in range(Y.shape[1]):                      # sign canonical: largest-|.| entry positive
        if Y[np.argmax(np.abs(Y[:, k])), k] < 0:
            Y[:, k] = -Y[:, k]
    return Y


def layout_pca3(X):
    from sklearn.decomposition import PCA
    return _canon(PCA(n_components=3, svd_solver="full").fit_transform(X))


def layout_autoencoder(X, seed=AE_SEED, epochs=AE_EPOCHS):
    import torch
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    Xt = torch.tensor(X, dtype=torch.float32)
    enc = torch.nn.Sequential(torch.nn.Linear(300, 64), torch.nn.Tanh(), torch.nn.Linear(64, 3))
    dec = torch.nn.Sequential(torch.nn.Linear(3, 64), torch.nn.Tanh(), torch.nn.Linear(64, 300))
    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()), lr=1e-3)
    for _ in range(epochs):
        opt.zero_grad()
        loss = torch.mean((dec(enc(Xt)) - Xt) ** 2)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return _canon(enc(Xt).numpy())


def layout_tsne(X, seed):
    # init="random" on purpose: with PCA init (sklearn's default) every seed gave the identical layout,
    # so the seed-spread caveat (Procrustes disparity across seeds) would be meaningless.
    from sklearn.manifold import TSNE
    n = len(X)
    return _canon(TSNE(n_components=3, perplexity=min(TSNE_PERPLEXITY, max(2, (n - 1) // 3)), init="random",
                       metric="cosine", random_state=seed, n_jobs=8).fit_transform(X))


def layout_umap(X, seed):
    import umap                                      # umap-learn; Runner needs it in the env
    return _canon(umap.UMAP(n_components=3, n_neighbors=min(UMAP_NEIGHBORS, len(X) - 1), min_dist=UMAP_MIN_DIST,
                            metric="cosine", random_state=seed).fit_transform(X))


def seed_spread(layouts):
    """Procrustes disparity of each other seed's layout against the shown seed (0 = identical up to rotation)."""
    from scipy.spatial import procrustes
    base = layouts[SHOWN_SEED]
    return {str(s): round(float(procrustes(base, Y)[2]), DECIMALS) for s, Y in layouts.items() if s != SHOWN_SEED}


def compute_layouts(X):
    out = {"pca3": dict(coords=layout_pca3(X), seeds=[None], seed_spread=None),
           "autoencoder": dict(coords=layout_autoencoder(X), seeds=[AE_SEED], seed_spread=None)}
    for name, fn, seeds in (("tsne", layout_tsne, TSNE_SEEDS), ("umap", layout_umap, UMAP_SEEDS)):
        runs = {s: fn(X, s) for s in seeds}
        out[name] = dict(coords=runs[SHOWN_SEED], seeds=list(seeds), seed_spread=seed_spread(runs))
    return out


# ---------------------------------------------------------------- assembly
def build_points(rows, lang, sp_en, sp_l):
    """Shared per-pair point table. kinds: w content word, n neighbour, s sentence marker. side: en | l."""
    pts, key_of = [], {}
    X = []

    def add(kind, side, word, vec, ex_id=None):
        key = (side, word) if kind in "wn" else (kind, side, ex_id)
        if key in key_of:
            if kind == "w" and pts[key_of[key]]["k"] == "n":
                pts[key_of[key]]["k"] = "w"
            return key_of[key]
        key_of[key] = len(pts)
        pts.append(dict(k=kind, side=side, word=word, ex=ex_id))
        X.append(vec)
        return key_of[key]

    per_ex = {}
    for r in rows:
        ids = dict(words_en=[], words_tr=[], nbrs_en=[], nbrs_tr=[], sent_en=None, sent_tr=None)
        for side, text, sp, wk, nk, sk in (("en", r["english"], sp_en, "words_en", "nbrs_en", "sent_en"),
                                           ("l", r["translation"], sp_l, "words_tr", "nbrs_tr", "sent_tr")):
            cw = content_words(text, "en" if side == "en" else lang, sp)
            for i in cw:
                ids[wk].append(add("w", side, sp.words[i], sp.X[i]))
                for j in sp.neighbours(i):
                    ids[nk].append(add("n", side, sp.words[j], sp.X[j]))
            ids[nk] = sorted(set(ids[nk]) - set(ids[wk]))
            if cw:
                m = unit(sp.X[cw].mean(0))
                ids[sk] = add("s", side, "[sentence]", m, r["id"])
        per_ex[r["id"]] = ids
    return pts, np.asarray(X, dtype=np.float64).reshape(-1, 300), per_ex


def build_pair_json(pair, rows, cos, pts, X, per_ex, layouts):
    sel = rank_pair(rows, cos)
    picked = {i: "good5" for i in sel["good5"]}
    picked.update({i: "bad5" for i in sel["bad5"]})
    ex = []
    for r in rows:
        ex.append(dict(id=r["id"], label_intended=r["label_intended"], english=r["english"],
                       translation=r["translation"], romanization=r.get("romanization", ""),
                       note_en=display_note(r.get("note_en", "")), cosine=round(float(cos[r["id"]]), 6),
                       selected=picked.get(r["id"], ""), label=LABEL, points=per_ex[r["id"]]))
    lay = {}
    for m in METHODS:
        L = layouts[m]
        lay[m] = dict(seeds=L["seeds"], shown_seed=(SHOWN_SEED if L["seeds"][0] is not None else None),
                      seed_spread=L["seed_spread"], coords=np.round(L["coords"], DECIMALS).tolist())
    doc = dict(schema_version=1, pair="en-" + pair, label=LABEL, caveats=CAVEATS, reviewer=REVIEWERS[pair],
               ranking_rule="LaBSE cosine; Good 5 = highest cosine of intended-good, Bad 5 = lowest cosine of "
                            "intended-bad, ties by id; disclosed statistic = bad rows above the median good row "
                            "",
               ranking=dict(sel, median_good_cosine=round(sel["median_good_cosine"], 6),
                            mean_good_cosine=round(sel["mean_good_cosine"], 6),
                            mean_bad_cosine=round(sel["mean_bad_cosine"], 6)),
               sentence_marker="unit mean of the sentence's content-word vectors in the 300-d space (not the LaBSE vector)",
               examples=ex,
               points=[dict(k=p["k"], side=p["side"], word=p["word"]) for p in pts],
               layouts=lay)
    if pair == "hi":
        doc["contributed"] = dict(
            note=CONTRIB_NOTE,
            items=[dict(i, label=LABEL) for i in CONTRIB_HI])
    return doc


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# the owner editorial removal 2026-12-04: zh-b07 and zh-b09 were dropped from examples_en_zh.csv (see examples_manifest.md).
# Rule and thresholds unchanged; these are the superseded numbers of the 20-row run, kept so nothing is hidden.
PREVIOUS_RUN_ZH = dict(
    note="superseded by editorial removal 2026-12-04 (zh-b07, zh-b09 removed; zh now 10 good / 8 bad)",
    n_bad=10, n_good=10, mean_bad_cosine=0.772489, median_bad_cosine=0.80782, min_bad_cosine=0.350412,
    max_bad_cosine=0.924724, n_bad_above_median_good=2, bad5=["zh-b04", "zh-b05", "zh-b02", "zh-b01", "zh-b03"],
    removed_cosines={"zh-b07": 0.893778, "zh-b09": 0.924724})


def build_sidecar(out_json, inputs, extra=None):
    import provstamp
    libs = {}
    for m in ("numpy", "sklearn", "scipy", "torch", "umap", "sentence_transformers", "jieba", "gensim"):
        try:
            libs[m] = __import__(m).__version__
        except Exception:
            libs[m] = None
    sc = dict(script="src/examples_view.py", output=str(out_json), label=LABEL, inputs=inputs,
              seeds=dict(autoencoder=AE_SEED, tsne=list(TSNE_SEEDS), umap=list(UMAP_SEEDS), shown=SHOWN_SEED),
              params=dict(k_nbr=K_NBR, skip_top=SKIP_TOP, ae_epochs=AE_EPOCHS, tsne_perplexity=TSNE_PERPLEXITY,
                          umap_n_neighbors=UMAP_NEIGHBORS, umap_min_dist=UMAP_MIN_DIST, n_pick=N_PICK),
              library_versions=libs, git_sha=provstamp.start_stamp()["start_git_hash"], **provstamp.start_stamp())
    if CSV_NAME["zh"] in " ".join(inputs):
        sc["previous_run"] = PREVIOUS_RUN_ZH
    sc.update(extra or {})
    return sc


def labse_cosines(rows, threads=8):
    import quixote_align
    m = quixote_align.get_model(threads)
    E = m.encode([r["english"] for r in rows], normalize_embeddings=True, batch_size=16, convert_to_numpy=True)
    T = m.encode([r["translation"] for r in rows], normalize_embeddings=True, batch_size=16, convert_to_numpy=True)
    return {r["id"]: float(np.dot(E[i].astype(np.float64), T[i].astype(np.float64))) for i, r in enumerate(rows)}


def run_pair(pair, out_dir, root=REPO_ROOT):
    rows = read_rows(pair, root)
    cos = labse_cosines(rows)
    sp_en, sp_l, pins = load_spaces(pair, root)
    pts, X, per_ex = build_points(rows, pair, sp_en, sp_l)
    doc = build_pair_json(pair, rows, cos, pts, X, per_ex, compute_layouts(X))
    out = Path(out_dir) / f"examples_en_{pair}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
    csv_path = Path(root) / SRC_DIR / CSV_NAME[pair]
    inputs = {SRC_DIR + "/" + CSV_NAME[pair]: sha256_file(csv_path)}
    inputs.update({k: v for k, v in pins.items()})
    sc = build_sidecar(out.name, inputs, dict(n_points=len(pts)))
    Path(str(out) + ".provenance.json").write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
    return out


def relabel_text(text):
    """Replace every superseded label (OLD_LABELS) in a JSON text as exact JSON string content; nothing else changes."""
    for old, new in OLD_LABELS.items():
        text = text.replace(old, new)
    return text


def display_note(note):
    """the rendered reading note without the word 'unsure' (prefix forms only); a note left as a fragment is
    reworded by NOTE_REWRITES (tail only). Idempotent."""
    note = UNSURE_RE.sub("", note)
    for pat, rep in NOTE_REWRITES:
        note = pat.sub(rep, note)
    return note


def clean_notes_text(text):
    """display_note applied to every `note_en` string of a JSON text (exact string content; all other bytes kept)
    plus the contributed-note tail fix. Returns (text, n_changed)."""
    n = 0

    def sub(m):
        nonlocal n
        new = display_note(m.group(2))
        n += new != m.group(2)
        return m.group(1) + new + m.group(3)
    text = NOTE_EN_RE.sub(sub, text)
    n += text.count(CONTRIB_NOTE_TAIL[0])
    return text.replace(*CONTRIB_NOTE_TAIL), n


def display_text(text):
    """The display copy of a built JSON text: labels (relabel_text), then notes (clean_notes_text)."""
    return clean_notes_text(relabel_text(text))[0]


def relabel_dir(d):
    """rewrite the display text of the built examples_view JSON in `d` in place. Data docs: exact text
    substitution (labels, then reading notes; all other bytes kept). Sidecars (*.provenance.json, rule 5): the label
    substitution plus a `relabel` record, and a `display_notes` record when their data doc's notes changed. Returns changed names."""
    changed, n_notes = [], {}
    files = sorted(Path(d).glob("*.json"))
    for p in [f for f in files if not f.name.endswith(".provenance.json")]:
        text = p.read_text(encoding="utf-8")
        new, n = clean_notes_text(relabel_text(text))
        if n:
            n_notes[p.name] = n
        if new == text:
            continue
        assert json.loads(new) is not None
        p.write_text(new, encoding="utf-8")
        changed.append(p.name)
    for p in [f for f in files if f.name.endswith(".provenance.json")]:
        text = p.read_text(encoding="utf-8")
        new = relabel_text(text)
        n_doc = n_notes.get(p.name[:-len(".provenance.json")], 0)
        if new == text and not n_doc:
            continue
        sc = json.loads(new)
        if new != text:
            sc["relabel"] = dict(script="src/examples_view.py --relabel", note=RELABEL_NOTE,
                                 n_replaced=sum(text.count(k) for k in OLD_LABELS))   # the old wording is not re-shipped
        if n_doc:
            rec = dict(script="src/examples_view.py --relabel", note=DISPLAY_NOTE, n_changed=n_doc)
            old = sc.get("display_notes")
            if old and old.get("note") != DISPLAY_NOTE:          # an earlier pass's record is kept, not overwritten (rule 5)
                rec["previous"] = old
            sc["display_notes"] = rec
        p.write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
        changed.append(p.name)
    return sorted(changed)


def drop_contrib_doc(doc):
    """remove the DROPPED_CONTRIB rows from a built doc's contributed group and the note sentence about them. Returns the ids
    removed (empty when there is nothing to do). Pure: only the contributed group changes."""
    removed = []
    for key in CONTRIB_KEYS:
        g = doc.get(key)
        if not g:
            continue
        keep = [i for i in g["items"] if i["id"].rsplit("-", 1)[-1] not in DROPPED_CONTRIB]
        removed += [i["id"] for i in g["items"] if i not in keep]
        g["items"] = keep
        if g.get("note", "").endswith(DROPPED_NOTE_TAIL):
            g["note"] = g["note"][:-len(DROPPED_NOTE_TAIL)] + "."
            removed = removed or ["note"]
    return removed


def drop_contrib_dir(d):
    """apply drop_contrib_doc to examples_en_*.json in `d` (same serialisation as run_pair, so every other byte is kept) and
    record it in the data doc's sidecar (rule 5). Idempotent. Returns changed names."""
    changed = []
    for p in sorted(Path(d).glob("examples_en_*.json")):
        if p.name.endswith(".provenance.json"):
            continue
        doc = json.loads(p.read_text(encoding="utf-8"))
        removed = drop_contrib_doc(doc)
        if not removed:
            continue
        p.write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True, separators=(",", ":")), encoding="utf-8")
        changed.append(p.name)
        side = Path(str(p) + ".provenance.json")
        if side.is_file():
            sc = json.loads(side.read_text(encoding="utf-8"))
            sc["contrib_drop"] = dict(script="src/examples_view.py --drop-contrib", note=DROP_NOTE,     # a count: the id is not re-shipped
                                      n_removed=sum(1 for i in removed if i != "note"))
            side.write_text(json.dumps(sc, indent=2, sort_keys=True), encoding="utf-8")
            changed.append(side.name)
    return changed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default=str(REPO_ROOT / "demo/site/examples_view"))
    ap.add_argument("--pairs", nargs="+", default=["zh", "hi"], choices=["zh", "hi"])
    ap.add_argument("--relabel", metavar="DIR", help="rewrite superseded labels and hedged reading notes in built JSON in DIR, then exit")
    ap.add_argument("--drop-contrib", metavar="DIR", help="remove the dropped contributed rows (DROPPED_CONTRIB) from built JSON in DIR, then exit")
    a = ap.parse_args(argv)
    if a.drop_contrib:
        print("dropped", drop_contrib_dir(a.drop_contrib) or "nothing")
        return
    if a.relabel:
        print("relabelled", relabel_dir(a.relabel) or "nothing")
        return
    for p in a.pairs:
        print("wrote", run_pair(p, a.out))


if __name__ == "__main__":
    main()
