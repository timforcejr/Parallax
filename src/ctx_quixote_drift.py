"""-- contextual drift between Cervantes' word and Ormsby's word, with controls
. ALL RESULTS PROVISIONAL
pending the G-C1 (sentence alignment) and G-C2 (word link) hand-checks.

Inputs (frozen upstream, read-only):
  models/ctx/quixote/vectors/<ch>.npz   XLM-R-base, 13 layers, fp16, dev+test
  models/ctx/quixote/mean_{es,en}_dev.npy  per-language per-layer DEV means (centering)
  data/quixote/ctx_vectors_index.tsv    one row per link (eflomal/simalign flags)
  data/quixote/word_align/tokens/<ch>.json  sentences + char offsets
  data/raw/poc/muse_en-es.txt           MUSE
  models/era/{esmod,enmod}/full.kv + models/align/W_esmod_to_enmod.npz  static drift

Pre-registered choices (fixed here BEFORE `select` ran; none tuned on test):
  * Truncation-fallback tokens (manifest n_truncation_fallbacks=1753: word
    span fell past the 256-subword cap, vector = first subword) are re-identified
    exactly as did (same tokenizer, same MAX_LEN, same subword_span) and every
    link touching one is DROPPED.
  * Distance = 1 - cos(v_es - mu_es[L], v_en - mu_en[L]); mu = dev-only means.
    Check: all-but-the-top (Mu & Viswanath 2018) removing the top ABTT_D=8
    (~768/100) PCs per language, PCs fit on DEV centred vectors only.
  * Shuffled baseline: each link's ES token paired with K_SHUF=5 EN tokens from
    OTHER sentences of the SAME chapter, same bin, never the same EN word form.
    Bin = (EN log-frequency quintile [edges from DEV tokens], capitalised-mid-
    sentence flag, EN suffix-class POS proxy). No POS tagger exists in either
    env (spaCy has no models, no stanza/nltk) -> the suffix class is a declared
    proxy for "same POS". Coarsening ladder if < K valid candidates:
    (fq,cap,suf) -> (fq,cap) -> (fq) -> chapter-wide; level counts reported.
  * Layer selection (DEV = odd chapters of Part I, eflomal links only -- SimAlign
    picked its links with XLM-R layer 8 so it would bias selection): argmax AUC =
    P(shuffled distance > aligned distance). Frozen to the layer-curve sidecar
    with a timestamp before any test chapter is opened; `score` refuses to run
    without it.
  * Frequency residualisation: OLS d ~ log1p(es_freq)+log1p(en_freq)+es_subwords+
    en_subwords fit on DEV at the frozen layer, applied to test. Confound rule
   : if |Spearman rho| of test distance with any covariate
    >= CONFOUND_RHO=0.20, the word ranking uses residualised distance only.
  * G-C3: test eflomal aligned median < shuffled 10th percentile; 95% bootstrap
    CI of the margin (p10_shuf - median_aligned) over sentences, BOOT=1000.
  * G-C4: Spearman rho between type-averaged contextual distance and static
    ESmod->ENmod distance 1-cos(unit(unit(v_es)W), unit(v_en)) over (es,en) pair
    types with >= MIN_PAIR=3 test eflomal occurrences in both static vocabs;
    bootstrap CI over types. >= 0.30 "agree", < 0.30 "disagree" (both findings).
  * Dictionary substitution (12.2.2 floor): ES word's MUSE gloss (the gloss most
    frequent in Ormsby, ties -> file order, content glosses only) placed in
    Ormsby's EN slot, sentence re-encoded, same layer/centering -> d_dict.
    Ormsby == a MUSE gloss -> d_dict = d_orm (no re-encode). Secondary: LaBSE
    sentence-similarity change sim(ES, EN_orig) - sim(ES, EN_sub).
  * Names / untranslated / honorifics are flagged, kept in the per-link CSV,
    excluded from the ranked word list (reasons in `flag` column).

Stages (NLPctx env; CPU only, <=16 threads):
  select   DEV only -> outputs/eval/ctx_quixote_layer_curve.csv (+sidecar, frozen layer)
  dictsub  TEST     -> dictionary-substitution re-encodes (per-chapter checkpoints)
  report            -> outputs/eval/ctx_quixote_distance.csv, ctx_quixote_words.csv,
                       ctx_quixote_examples.json, gates, sidecars
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_QUIXOTE, DATA_RAW, MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

CTX_DIR = MODELS / "ctx" / "quixote"
VEC_DIR = CTX_DIR / "vectors"
CTX_MANIFEST = CTX_DIR / "manifest.json"
MEAN_ES = CTX_DIR / "mean_es_dev.npy"
MEAN_EN = CTX_DIR / "mean_en_dev.npy"
TOK_DIR = DATA_QUIXOTE / "word_align" / "tokens"
INDEX_TSV = DATA_QUIXOTE / "ctx_vectors_index.tsv"
MUSE_DICT = DATA_RAW / "poc" / "muse_en-es.txt"
STATIC_ES = MODELS / "era" / "esmod" / "full.kv"
STATIC_EN = MODELS / "era" / "enmod" / "full.kv"
STATIC_W = MODELS / "align" / "W_esmod_to_enmod.npz"

WORK = CTX_DIR / "d26"
FLAGS_TSV = WORK / "token_flags.tsv"
DEV_STATS = WORK / "dev_stats.npz"          # ABTT PCs + residualisation coefs (dev only)
TEST_LINKS = WORK / "test_links.tsv"
TEST_SHUF = WORK / "test_shuffled.npz"
DICTSUB_DIR = WORK / "dictsub"

CURVE_CSV = OUTPUTS_EVAL / "ctx_quixote_layer_curve.csv"
DIST_CSV = OUTPUTS_EVAL / "ctx_quixote_distance.csv"
WORDS_CSV = OUTPUTS_EVAL / "ctx_quixote_words.csv"
EXAMPLES_JSON = OUTPUTS_EVAL / "ctx_quixote_examples.json"

N_LAYERS = 13
MAX_LEN = 256  # MAX_LEN, used to re-identify truncation fallbacks
SEED = 20260927
K_SHUF = 5
N_FREQ_BINS = 5
ABTT_D = 8
BOOT = 1000
MIN_OCC = 5
MIN_PAIR = 3
CONFOUND_RHO = 0.20
AGREE_RHO = 0.30
PROVISIONAL = "PROVISIONAL pending G-C1 (sentence alignment >=90%) and G-C2 (word links >=80%) hand-checks"

# Honorifics / forms of address, flagged not ranked (they are near-untranslatable
# register markers rather than lexical choices; transparent list).
TITLES_ES = {"señor", "señora", "señores", "señoras", "don", "doña", "vuestra", "vuestras",
             "merced", "mercedes", "vuesa", "vuesas", "vuesasmercedes", "sor", "fray"}
# Proper names that may appear sentence-initially (caps rule misses them there).
NAMES_ES = {"quijote", "sancho", "panza", "dulcinea", "rocinante", "toboso", "mancha",
            "cide", "hamete", "benengeli", "cardenio", "dorotea", "luscinda", "fernando",
            "sansón", "carrasco", "teresa", "maese", "nicolás", "pedro", "anselmo", "lotario",
            "camila", "zoraida", "leandra", "basilio", "quiteria", "camacho", "altisidora",
            "montesinos", "durandarte", "belerma", "amadís", "gaula", "roldán", "reinaldos",
            "mambrino", "clavileño", "barataria", "tosilos", "rodríguez", "sanchica", "quijana",
            "quijada", "alonso", "ginés", "pasamonte", "rucio", "zaragoza", "barcelona"}
# Function words 's ASCII-only STOP_ES lets through (accented forms like él/más/
# mío, possessives, plural relatives, aux forms): flagged, not ranked. itself is
# left untouched (upstream artifact); this is a -side reporting filter.
FUNCTION_ES = set("""
él más según sí qué cuál cuáles cuales quién quiénes cómo cuándo dónde mí ti tú mío mía míos
mías suyo suya suyos suyas tuyo tuya tuyos tuyas consigo conmigo contigo había habían habría
habrían hubiera hubieran hubiese hubiesen hubo sido siendo estar está están estaba estaban
esto eso aquello algo nada nadie alguno alguna algunos algunas algún ningún ninguno ninguna
otro otra otros otras mismo misma mismos mismas todo toda todos todas así aquí allí ahí acá
allá entonces luego también tampoco aún todavía siempre nunca jamás cuanto cuanta cuantos
cuantas cuánto cuánta ser haber hay habiendo estando sea sean fuese fuera fuesen fueran
éste ésta éstos éstas ése ésa ésos ésas aquél aquélla aquéllos aquéllas
""".split())
# Early-modern spellings / de+pronoun contractions (XLM-R is weak on 1600 Spanish,
ARCHAIC_ES = set("""
della dellas dello dellos dél deste desta destos destas desto dese desa desos desas deso
mesmo mesma mesmos mesmas ansí ansimesmo asimesmo efeto efetos dalle dalla dallo decille
agora priesa trujo truje trujeron recebir recebido perfeto perfeta estotro estotra aqueste
aquesta aquestos aquestas otrosí vuesa vee vees veen veemos
""".split())
# Semantic field (chivalry / honour / madness): ES side of era_quixote_pca3d's
# FIELD_ES_EN + ES equivalents of poc_drift_pca3d's FIELD list, with plurals.
FIELD_ES = {
    "chivalry": ["caballero", "caballeros", "caballería", "caballerías", "andante", "andantes",
                 "escudero", "escuderos", "aventura", "aventuras", "batalla", "batallas",
                 "espada", "caballo", "castillo", "castillos", "gigante", "gigantes",
                 "encantador", "encantadores", "dama", "damas", "doncella", "doncellas", "rey"],
    "honour": ["honra", "honor", "fama", "gloria", "vergüenza", "valor", "valentía",
               "justicia", "verdad", "fortuna", "hermosura", "amor"],
    "madness": ["locura", "locuras", "loco", "loca", "locos", "sandio", "mentecato",
                "juicio", "disparates", "disparate"],
}
_SUFFIX = [("adv", ("ly",)), ("verb", ("ing", "ed")),
           ("noun", ("tion", "sion", "ness", "ment", "ity", "ance", "ence", "ship", "hood", "er", "or")),
           ("adj", ("ous", "ful", "ive", "able", "ible", "al", "less"))]


# --------------------------------------------------------------------- utils
def _rel(p: Path) -> str:
    try:
        return str(Path(p).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _git(*a) -> str:
    return subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def _sha(p: Path, buf: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _fileinfo(p: Path, sha: bool = True) -> dict:
    st = p.stat()
    d = dict(path=_rel(p), mtime=datetime.fromtimestamp(st.st_mtime, timezone.utc).isoformat(),
             size=st.st_size)
    if sha:
        d["sha256"] = _sha(p)
    return d


def unit(M: np.ndarray) -> np.ndarray:
    M = np.asarray(M, dtype=np.float32)
    return M / (np.linalg.norm(M, axis=-1, keepdims=True) + 1e-9)


def cos_dist(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return 1.0 - np.sum(unit(A) * unit(B), axis=-1)


def read_index() -> list[dict]:
    with INDEX_TSV.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        r["row"] = int(r["row"])
        r["es_key"] = int(r["es_key"])
        r["en_key"] = int(r["en_key"])
        r["es_freq"] = int(r["es_freq"])
        r["en_freq"] = int(r["en_freq"])
        r["eflomal"] = r["eflomal"] == "True"
        r["simalign"] = r["simalign"] == "True"
        for k in ("es_start", "es_end", "en_start", "en_end"):
            r[k] = int(r[k])
    return rows


def link_source(ef: bool, sa: bool) -> str:
    return "both" if ef and sa else ("eflomal_only" if ef else "simalign_only")


def dev_chapters(index: list[dict]) -> list[str]:
    return sorted({r["chapter"] for r in index if r["split"] == "dev"})


def test_chapters(index: list[dict]) -> list[str]:
    return sorted({r["chapter"] for r in index if r["split"] == "test"})


# ------------------------------------------------------- shuffled baseline
def suffix_class(word: str) -> str:
    w = word.lower()
    for name, sufs in _SUFFIX:
        if len(w) > 4 and w.endswith(sufs):
            return name
    return "other"


def freq_bin_edges(freqs, n_bins: int = N_FREQ_BINS) -> np.ndarray:
    x = np.log1p(np.asarray(freqs, dtype=np.float64))
    return np.quantile(x, np.linspace(0, 1, n_bins + 1)[1:-1])


def en_bin(word: str, tok_idx: int, freq: int, edges: np.ndarray) -> tuple:
    fq = int(np.searchsorted(edges, math.log1p(freq), side="right"))
    cap = int(word[:1].isupper() and tok_idx > 0)
    return (fq, cap, suffix_class(word))


def _level_key(b: tuple, level: int) -> tuple:
    return (b, b[:2], b[:1], ())[level]


def build_shuffled(link_rows: np.ndarray, link_lower: list[str], link_bins: list[tuple],
                   cand_rows: np.ndarray, cand_lower: list[str], cand_bins: list[tuple],
                   k: int, rng: np.random.Generator):
    """Shuffled-link builder for ONE chapter.

    Each link i (sentence row link_rows[i], EN word form link_lower[i], bin
    link_bins[i]) draws k candidate EN tokens from a DIFFERENT sentence of the
    same chapter with a different word form, matching the bin at the finest
    level that offers >= k valid candidates (0=(fq,cap,suf), 1=(fq,cap), 2=(fq),
    3=any). Sampling is without replacement. If even level 3 has fewer than k
    valid candidates, draws what exists (possibly 0).
    Returns (link_idx, cand_idx, level) int arrays of equal length.
    """
    lower_ids = {w: n for n, w in enumerate(sorted(set(cand_lower) | set(link_lower)))}
    c_low = np.array([lower_ids[w] for w in cand_lower], dtype=np.int64)
    pools = [defaultdict(list) for _ in range(4)]
    for ci, b in enumerate(cand_bins):
        for lv in range(4):
            pools[lv][_level_key(b, lv)].append(ci)
    pools = [{kk: np.asarray(v, dtype=np.int64) for kk, v in p.items()} for p in pools]
    out_l, out_c, out_lv = [], [], []
    for i in range(len(link_rows)):
        lid = lower_ids[link_lower[i]]
        chosen, lv_used = None, 3
        for lv in range(4):
            pool = pools[lv].get(_level_key(link_bins[i], lv))
            if pool is None:
                continue
            ok = pool[(cand_rows[pool] != link_rows[i]) & (c_low[pool] != lid)]
            if len(ok) >= k or lv == 3:
                chosen, lv_used = ok, lv
                break
        if chosen is None or len(chosen) == 0:
            continue
        pick = rng.choice(chosen, size=min(k, len(chosen)), replace=False)
        out_l.extend([i] * len(pick))
        out_c.extend(pick.tolist())
        out_lv.extend([lv_used] * len(pick))
    return (np.asarray(out_l, dtype=np.int64), np.asarray(out_c, dtype=np.int64),
            np.asarray(out_lv, dtype=np.int64))


def auc_greater(pos: np.ndarray, neg: np.ndarray) -> float:
    """P(neg > pos) + 0.5 P(tie): probability a shuffled distance exceeds an aligned one."""
    from scipy.stats import rankdata
    allv = np.concatenate([pos, neg])
    r = rankdata(allv)
    rn = r[len(pos):].sum()
    n1, n0 = len(neg), len(pos)
    return float((rn - n1 * (n1 + 1) / 2) / (n1 * n0))


# ------------------------------------------------------- token flags
def compute_token_flags(index: list[dict]) -> dict:
    """Re-identify truncation fallbacks + subword counts per (chapter, side, key)."""
    from ctx_extract_quixote import MODEL_ID, HF_HOME, hf_revision, subword_span
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=hf_revision(MODEL_ID), use_fast=True,
                                        cache_dir=HF_HOME / "hub")
    need = defaultdict(set)
    for r in index:
        need[r["chapter"]].add(("es", r["es_key"]))
        need[r["chapter"]].add(("en", r["en_key"]))
    flags = {}
    for ch in sorted(need):
        rows = json.loads((TOK_DIR / f"{ch}.json").read_text(encoding="utf-8"))
        enc_cache = {}
        for side, key in sorted(need[ch]):
            pos, tid = divmod(key, 10_000)
            if (side, pos) not in enc_cache:
                enc = tok(rows[pos][f"{side}_text"], truncation=True, max_length=MAX_LEN,
                          return_offsets_mapping=True, return_special_tokens_mask=True)
                enc_cache[(side, pos)] = (enc["offset_mapping"], enc["special_tokens_mask"])
            offs, spec = enc_cache[(side, pos)]
            t = rows[pos][f"{side}_tok"][tid]
            idx = subword_span(offs, spec, t["start"], t["end"])
            flags[(ch, side, key)] = (len(idx) == 0, len(idx))
    return flags


def load_token_flags(index: list[dict]) -> dict:
    if not FLAGS_TSV.exists():
        ensure_dir(WORK)
        flags = compute_token_flags(index)
        with FLAGS_TSV.open("w") as f:
            f.write("chapter\tside\tkey\tfallback\tn_subwords\n")
            for (ch, side, key), (fb, n) in sorted(flags.items()):
                f.write(f"{ch}\t{side}\t{key}\t{int(fb)}\t{n}\n")
    flags = {}
    with FLAGS_TSV.open() as f:
        next(f)
        for line in f:
            ch, side, key, fb, n = line.rstrip("\n").split("\t")
            flags[(ch, side, int(key))] = (fb == "1", int(n))
    return flags


# ------------------------------------------------------- chapter vectors
def load_chapter(ch: str, allowed_split: str, index_split: dict[str, str], layers=None):
    """Load one chapter's vectors. Refuses a chapter whose split != allowed_split
    (the dev-only guarantee is enforced here, not by convention)."""
    if index_split[ch] != allowed_split:
        raise PermissionError(f"{ch} is split={index_split[ch]!r}; this stage may only read "
                              f"{allowed_split!r} chapters")
    z = np.load(VEC_DIR / f"{ch}.npz")
    es_keys, en_keys = z["es_keys"], z["en_keys"]
    es_v, en_v = z["es_vecs"], z["en_vecs"]
    if layers is not None:
        es_v, en_v = es_v[:, layers, :], en_v[:, layers, :]
    return es_keys, es_v, en_keys, en_v


def _chapter_arrays(links: list[dict], flags: dict, edges: np.ndarray, seed_salt: str):
    """Per-chapter: drop fallback links, build EN candidate set + shuffled draws."""
    ch = links[0]["chapter"]
    keep = [r for r in links if not flags[(ch, "es", r["es_key"])][0]
            and not flags[(ch, "en", r["en_key"])][0]]
    # candidate EN tokens: every non-fallback EN token with a vector in this chapter
    cand = {}
    for r in links:
        if not flags[(ch, "en", r["en_key"])][0]:
            cand[r["en_key"]] = r
    c_keys = np.array(sorted(cand), dtype=np.int64)
    c_rows = c_keys // 10_000
    c_lower = [cand[k]["en_word"].lower() for k in c_keys]
    c_bins = [en_bin(cand[k]["en_word"], int(k % 10_000), cand[k]["en_freq"], edges) for k in c_keys]
    l_rows = np.array([r["row"] for r in keep], dtype=np.int64)
    l_lower = [r["en_word"].lower() for r in keep]
    l_bins = [en_bin(r["en_word"], r["en_key"] % 10_000, r["en_freq"], edges) for r in keep]
    rng = np.random.default_rng([SEED, int(hashlib.md5((seed_salt + ch).encode()).hexdigest()[:8], 16)])
    li, ci, lv = build_shuffled(l_rows, l_lower, l_bins, c_rows, c_lower, c_bins, K_SHUF, rng)
    return keep, c_keys, li, ci, lv


def _gather(keys_arr: np.ndarray, vecs: np.ndarray, want: np.ndarray) -> np.ndarray:
    pos = np.searchsorted(keys_arr, want)
    assert np.all(keys_arr[pos] == want), "key missing from chapter npz"
    return vecs[pos]


def _dev_edges(index: list[dict]) -> np.ndarray:
    dev_en = {(r["chapter"], r["en_key"]): r["en_freq"] for r in index if r["split"] == "dev"}
    return freq_bin_edges(list(dev_en.values()))


# ------------------------------------------------------- stage: select (DEV only)
def select_layer(index: list[dict], flags: dict, loader, mean_es: np.ndarray, mean_en: np.ndarray):
    """Layer sweep on DEV chapters only. `loader(ch, allowed_split)` must refuse
    non-dev chapters. Returns (curve rows, chosen layer, per-layer dev arrays)."""
    edges = _dev_edges(index)
    by_ch = defaultdict(list)
    for r in index:
        if r["split"] == "dev":
            by_ch[r["chapter"]].append(r)
    al = {src: [[] for _ in range(N_LAYERS)] for src in ("eflomal", "simalign")}
    sh = {src: [[] for _ in range(N_LAYERS)] for src in ("eflomal", "simalign")}
    dev_keep, n_dropped = [], 0
    es_centred_L, en_centred_L = [], []
    for ch in sorted(by_ch):
        keep, c_keys, li, ci, lv = _chapter_arrays(by_ch[ch], flags, edges, "dev")
        n_dropped += len(by_ch[ch]) - len(keep)
        es_keys, es_v, en_keys, en_v = loader(ch, "dev")
        E = _gather(es_keys, es_v, np.array([r["es_key"] for r in keep])).astype(np.float32)
        F = _gather(en_keys, en_v, np.array([r["en_key"] for r in keep])).astype(np.float32)
        C = _gather(en_keys, en_v, c_keys).astype(np.float32)
        E -= mean_es[None]
        F -= mean_en[None]
        C -= mean_en[None]
        for L in range(N_LAYERS):
            d_al = cos_dist(E[:, L], F[:, L])
            d_sh = cos_dist(E[li, L], C[ci, L])
            for src in ("eflomal", "simalign"):
                m = np.array([r[src] for r in keep])
                al[src][L].append(d_al[m])
                sh[src][L].append(d_sh[m[li]])
        es_centred_L.append(E)
        en_centred_L.append(F)
        dev_keep.extend(keep)
    curve = []
    for L in range(N_LAYERS):
        row = dict(layer=L)
        for src in ("eflomal", "simalign"):
            a = np.concatenate(al[src][L])
            s = np.concatenate(sh[src][L])
            pooled = math.sqrt((a.var() + s.var()) / 2)
            row.update({f"{src}_auc": round(auc_greater(a, s), 5),
                        f"{src}_cohen_d": round(float((s.mean() - a.mean()) / pooled), 4),
                        f"{src}_median_aligned": round(float(np.median(a)), 5),
                        f"{src}_p10_shuffled": round(float(np.percentile(s, 10)), 5),
                        f"{src}_margin": round(float(np.percentile(s, 10) - np.median(a)), 5),
                        f"{src}_n_aligned": len(a), f"{src}_n_shuffled": len(s)})
        curve.append(row)
    chosen = max(curve, key=lambda r: (r["eflomal_auc"], -r["layer"]))["layer"]
    return curve, chosen, dict(dev_keep=dev_keep, n_dropped=n_dropped,
                               E=np.concatenate(es_centred_L), F=np.concatenate(en_centred_L))


def _covariates(links: list[dict], flags: dict) -> np.ndarray:
    X = [[1.0, math.log1p(r["es_freq"]), math.log1p(r["en_freq"]),
          flags[(r["chapter"], "es", r["es_key"])][1], flags[(r["chapter"], "en", r["en_key"])][1]]
         for r in links]
    return np.asarray(X, dtype=np.float64)


def cmd_select(args) -> None:
    index = read_index()
    split_of = {r["chapter"]: r["split"] for r in index}
    side_path = CURVE_CSV.with_suffix(".provenance.json")
    if side_path.exists() and not args.force:
        old = json.loads(side_path.read_text())
        raise SystemExit(f"ABORT: layer already frozen at {old['extra']['frozen_layer']} "
                         f"({old['extra']['frozen_at']}); --force only if test was never scored")
    flags = load_token_flags(index)
    n_fb_tokens = sum(1 for v in flags.values() if v[0])
    n_fb_dev = sum(1 for (ch, _, _), v in flags.items() if v[0] and split_of[ch] == "dev")
    mean_es, mean_en = np.load(MEAN_ES), np.load(MEAN_EN)
    t0 = time.time()
    curve, chosen, dev = select_layer(index, flags,
                                      lambda ch, sp: load_chapter(ch, sp, split_of), mean_es, mean_en)
    print(f"[select] {len(dev['dev_keep'])} dev links ({dev['n_dropped']} fallback-dropped), "
          f"{time.time() - t0:.0f}s; chosen layer {chosen}", flush=True)
    for r in curve:
        print(f"  L{r['layer']:2d} auc_ef={r['eflomal_auc']:.4f} d={r['eflomal_cohen_d']:.3f} "
              f"margin={r['eflomal_margin']:+.4f} | auc_sa={r['simalign_auc']:.4f}")
    # dev-only statistics at the frozen layer: ABTT PCs + residualisation coefficients
    E, F = dev["E"][:, chosen].astype(np.float64), dev["F"][:, chosen].astype(np.float64)
    pcs_es = np.linalg.svd(E - E.mean(0), full_matrices=False)[2][:ABTT_D]
    pcs_en = np.linalg.svd(F - F.mean(0), full_matrices=False)[2][:ABTT_D]
    ef = np.array([r["eflomal"] for r in dev["dev_keep"]])
    d_dev = cos_dist(E, F)
    X = _covariates(dev["dev_keep"], flags)
    coef, *_ = np.linalg.lstsq(X[ef], d_dev[ef], rcond=None)
    ensure_dir(WORK)
    np.savez(DEV_STATS, layer=chosen, pcs_es=pcs_es.astype(np.float32),
             pcs_en=pcs_en.astype(np.float32), resid_coef=coef, dev_mean_dist=float(d_dev[ef].mean()))
    with CURVE_CSV.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(curve[0]))
        w.writeheader()
        w.writerows(curve)
    side = dict(
        timestamp=_now(), git_hash=_git("rev-parse", "HEAD"), git_dirty=bool(_git("status", "--porcelain")),
        script=_rel(Path(__file__)), argv=sys.argv, interpreter=sys.executable,
        status=PROVISIONAL,
        embeddings=[dict(path=_rel(VEC_DIR), note="XLM-R-base 13-layer fp16; DEV chapters only read here",
                         ctx_manifest=_fileinfo(CTX_MANIFEST))],
        corpus=dict(index=_fileinfo(INDEX_TSV), split="dev = odd chapters of Part I (tokens/*.json split field)",
                    dev_chapters=dev_chapters(index)),
        seed_dictionary=None,
        extra=dict(directive="", variant_tag="contextual XLM-R-base (12.5; not A/B/C)",
                   frozen_layer=int(chosen), frozen_at=_now(),
                   criterion="argmax over layers of DEV eflomal AUC P(shuffled dist > aligned dist), "
                             "per-language centred; tie -> lower layer",
                   centering=dict(mean_es=_fileinfo(MEAN_ES), mean_en=_fileinfo(MEAN_EN)),
                   truncation_fallback_tokens_total=n_fb_tokens, truncation_fallback_tokens_dev=n_fb_dev,
                   ctx_manifest_n_truncation_fallbacks=json.loads(CTX_MANIFEST.read_text())["pooling"][
                       "n_truncation_fallbacks"],
                   dev_links_dropped_fallback=dev["n_dropped"],
                   dev_means_note="dev means include the dev fallback tokens (first-subword vectors); "
                                  f"{n_fb_dev} of the dev tokens -- used as-is per instruction",
                   shuffled=dict(k=K_SHUF, bins="EN logfreq quintile (dev edges) x cap-mid-sentence x "
                                 "suffix-class POS proxy; ladder -> (fq,cap) -> (fq) -> chapter",
                                 seed=SEED),
                   abtt_d=ABTT_D, dev_stats=_rel(DEV_STATS),
                   residualisation_coef=dict(zip(["const", "log1p_es_freq", "log1p_en_freq",
                                                  "es_subwords", "en_subwords"],
                                                 [round(float(c), 6) for c in coef])),
                   simalign_note="SimAlign curve informational only (circular: links chosen by XLM-R L8)"))
    side_path.write_text(json.dumps(side, indent=1, ensure_ascii=False))
    print(f"[select] wrote {_rel(CURVE_CSV)} + sidecar (frozen layer {chosen})")


def require_freeze() -> tuple[int, str]:
    side_path = CURVE_CSV.with_suffix(".provenance.json")
    if not side_path.exists() or not DEV_STATS.exists():
        raise SystemExit("ABORT: no frozen layer -- run `select` (dev only) first")
    ex = json.loads(side_path.read_text())["extra"]
    if "frozen_layer" not in ex or "frozen_at" not in ex:
        raise SystemExit("ABORT: layer-curve sidecar has no frozen_layer/frozen_at")
    st = np.load(DEV_STATS)
    if int(st["layer"]) != int(ex["frozen_layer"]):
        raise SystemExit("ABORT: dev_stats layer != frozen layer")
    return int(ex["frozen_layer"]), ex["frozen_at"]


def abtt(X: np.ndarray, pcs: np.ndarray) -> np.ndarray:
    return X - (X @ pcs.T) @ pcs


# ------------------------------------------------------- stage: score (TEST)
def cmd_score(args) -> None:
    L, frozen_at = require_freeze()
    index = read_index()
    split_of = {r["chapter"]: r["split"] for r in index}
    flags = load_token_flags(index)
    st = np.load(DEV_STATS)
    mu_es, mu_en = np.load(MEAN_ES)[L], np.load(MEAN_EN)[L]
    edges = _dev_edges(index)
    by_ch = defaultdict(list)
    for r in index:
        if r["split"] == "test":
            by_ch[r["chapter"]].append(r)
    out, sh_link, sh_d, sh_dab, sh_lv = [], [], [], [], []
    n_drop = 0
    t0 = time.time()
    for ch in sorted(by_ch):
        keep, c_keys, li, ci, lv = _chapter_arrays(by_ch[ch], flags, edges, "test")
        n_drop += len(by_ch[ch]) - len(keep)
        es_keys, es_v, en_keys, en_v = load_chapter(ch, "test", split_of, layers=L)
        E = _gather(es_keys, es_v, np.array([r["es_key"] for r in keep])).astype(np.float32) - mu_es
        F = _gather(en_keys, en_v, np.array([r["en_key"] for r in keep])).astype(np.float32) - mu_en
        C = _gather(en_keys, en_v, c_keys).astype(np.float32) - mu_en
        d = cos_dist(E, F)
        Ea, Fa, Ca = abtt(E, st["pcs_es"]), abtt(F, st["pcs_en"]), abtt(C, st["pcs_en"])
        dab = cos_dist(Ea, Fa)
        ds = cos_dist(E[li], C[ci])
        dsab = cos_dist(Ea[li], Ca[ci])
        base = len(out)
        for i, r in enumerate(keep):
            out.append(dict(r, dist=float(d[i]), dist_abtt=float(dab[i])))
        sh_link.append(li + base)
        sh_d.append(ds)
        sh_dab.append(dsab)
        sh_lv.append(lv)
    X = _covariates(out, flags)
    resid = np.array([o["dist"] for o in out]) - X @ st["resid_coef"]
    for o, rr, x in zip(out, resid, X):
        o["dist_resid"] = float(rr)
        o["es_subwords"], o["en_subwords"] = int(x[3]), int(x[4])
    sh_link, sh_d, sh_dab, sh_lv = map(np.concatenate, (sh_link, sh_d, sh_dab, sh_lv))
    ensure_dir(WORK)
    np.savez(TEST_SHUF, link=sh_link, dist=sh_d.astype(np.float32), dist_abtt=sh_dab.astype(np.float32),
             level=sh_lv, layer=L)
    cols = ["chapter", "row", "es_key", "en_key", "es_word", "en_word", "es_start", "es_end",
            "en_start", "en_end", "eflomal", "simalign", "es_freq", "en_freq", "es_subwords",
            "en_subwords", "dist", "dist_abtt", "dist_resid"]
    with TEST_LINKS.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter="\t", extrasaction="ignore")
        w.writeheader()
        w.writerows(out)
    json.dump(dict(layer=L, frozen_at=frozen_at, scored_at=_now(), n_links=len(out),
                   n_dropped_fallback=n_drop), (WORK / "score_meta.json").open("w"))
    print(f"[score] layer {L}: {len(out)} test links ({n_drop} fallback-dropped), "
          f"{len(sh_d)} shuffled draws, {time.time() - t0:.0f}s")


# ------------------------------------------------------- stage: dictsub (TEST)
def load_muse_es_en() -> dict[str, list[str]]:
    out = defaultdict(list)
    for line in MUSE_DICT.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) == 2:
            en, es = t[0].lower(), t[1].lower()
            if en not in out[es]:
                out[es].append(en)
    return out


def pick_gloss(es_lower: str, muse: dict, en_freq: dict, is_content) -> str | None:
    cands = [g for g in muse.get(es_lower, []) if is_content(g, "en") and g.isalpha()
             and g != es_lower]  # MUSE identity entries (don->don, sancho->sancho) are not glosses
    if not cands:
        return None
    return max(cands, key=lambda g: (en_freq.get(g, 0), -cands.index(g)))


def substitute(text: str, start: int, end: int, gloss: str, orig: str) -> tuple[str, int, int]:
    g = gloss[:1].upper() + gloss[1:] if orig[:1].isupper() else gloss
    return text[:start] + g + text[end:], start, start + len(g)


def cmd_dictsub(args) -> None:
    L, _ = require_freeze()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    from ctx_extract_quixote import load_encoder, subword_span, word_freq_table
    from quixote_wordalign import is_content
    import quixote_align
    tok, model, rev, torch = load_encoder()
    torch.set_num_threads(args.threads)
    labse = quixote_align.get_model(args.threads)
    mu_es, mu_en = np.load(MEAN_ES)[L], np.load(MEAN_EN)[L]
    _, fen = word_freq_table()
    muse = load_muse_es_en()
    links = _read_test_links()
    ensure_dir(DICTSUB_DIR)
    by_ch = defaultdict(list)
    for i, r in enumerate(links):
        if r["eflomal"]:
            by_ch[r["chapter"]].append(i)

    def encode_layer(texts, spans):
        vecs = np.zeros((len(texts), 768), dtype=np.float32)
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        for s in range(0, len(order), args.batch):
            chunk = order[s:s + args.batch]
            enc = tok([texts[i] for i in chunk], padding=True, truncation=True, max_length=MAX_LEN,
                      return_offsets_mapping=True, return_special_tokens_mask=True, return_tensors="pt")
            offs = enc.pop("offset_mapping").tolist()
            spec = enc.pop("special_tokens_mask").tolist()
            with torch.inference_mode():
                h = model(**enc).hidden_states[L].float().numpy()
            for b, i in enumerate(chunk):
                idx = subword_span(offs[b], spec[b], *spans[i])
                vecs[i] = h[b, idx].mean(0) if idx else np.nan
        return vecs

    t0 = time.time()
    sanity_done = (WORK / "dictsub_sanity.json").exists()
    for n_ch, ch in enumerate(sorted(by_ch)):
        out_p = DICTSUB_DIR / f"{ch}.tsv"
        # resumable + refreshable: reuse a stored row only if its gloss is still the one
        # pick_gloss() chooses (re-encodes just the links whose gloss rule changed)
        prev = {}
        if out_p.exists():
            with out_p.open() as f:
                prev = {int(x["link_id"]): x for x in csv.DictReader(f, delimiter="\t")}
        rows = json.loads((TOK_DIR / f"{ch}.json").read_text(encoding="utf-8"))
        recs, subs = [], []
        for i in by_ch[ch]:
            r = links[i]
            es_l, en_l = r["es_word"].lower(), r["en_word"].lower()
            g = pick_gloss(es_l, muse, fen, is_content)
            match = en_l in muse.get(es_l, []) and en_l != es_l
            if i in prev and prev[i]["gloss"] == (g or "") and (
                    g is None or prev[i]["dict_match"] == str(int(match))):
                recs.append(prev[i])
                continue
            if g is None:
                recs.append(dict(link_id=i, gloss="", dict_match="", d_dict="", labse_delta=""))
                continue
            rec = dict(link_id=i, gloss=g, dict_match=int(match), d_dict=r["dist"] if match else None,
                       labse_delta=0.0 if match else None)
            recs.append(rec)
            if not match:
                en_text = rows[r["row"]]["en_text"]
                txt, s, e = substitute(en_text, r["en_start"], r["en_end"], g, r["en_word"])
                subs.append((rec, r, txt, s, e))
        if subs:
            V = encode_layer([t for _, _, t, _, _ in subs], [(s, e) for _, _, _, s, e in subs])
            # ES vectors: stored vectors (same model/layer), centred
            z = np.load(VEC_DIR / f"{ch}.npz")
            es_keys = z["es_keys"]
            Ev = _gather(es_keys, z["es_vecs"][:, L, :], np.array([r["es_key"] for _, r, _, _, _ in subs]))
            dd = cos_dist(Ev.astype(np.float32) - mu_es, V - mu_en)
            es_txt = sorted({rows[r["row"]]["es_text"] for _, r, _, _, _ in subs})
            en_txt = sorted({rows[r["row"]]["en_text"] for _, r, _, _, _ in subs})
            emb = labse.encode(es_txt + en_txt + [t for _, _, t, _, _ in subs], batch_size=64,
                               normalize_embeddings=True, convert_to_numpy=True)
            e_es = dict(zip(es_txt, emb[:len(es_txt)]))
            e_en = dict(zip(en_txt, emb[len(es_txt):len(es_txt) + len(en_txt)]))
            e_sub = emb[len(es_txt) + len(en_txt):]
            for k, (rec, r, _, _, _) in enumerate(subs):
                rec["d_dict"] = float(dd[k])
                es_e = e_es[rows[r["row"]]["es_text"]]
                rec["labse_delta"] = float(es_e @ e_en[rows[r["row"]]["en_text"]] - es_e @ e_sub[k])
            if not sanity_done:
                # re-encode the ORIGINAL sentences for up to 100 links -> must match stored vectors
                smp = subs[:100]
                V0 = encode_layer([rows[r["row"]]["en_text"] for _, r, _, _, _ in smp],
                                  [(r["en_start"], r["en_end"]) for _, r, _, _, _ in smp])
                S0 = _gather(z["en_keys"], z["en_vecs"][:, L, :],
                             np.array([r["en_key"] for _, r, _, _, _ in smp])).astype(np.float32)
                err = float(np.max(np.abs(V0 - S0)))
                cmin = float(np.min(np.sum(unit(V0) * unit(S0), axis=1)))
                json.dump(dict(chapter=ch, n=len(smp), max_abs_err=err, min_cos=cmin, layer=L),
                          (WORK / "dictsub_sanity.json").open("w"))
                print(f"[dictsub] sanity re-encode vs stored: max|err|={err:.4g} min cos={cmin:.6f}")
                if cmin < 0.999:
                    raise SystemExit("ABORT: re-encoded vectors do not match stored vectors")
                sanity_done = True
        if prev and len(prev) == len(recs) and all(rec is prev.get(int(rec["link_id"])) for rec in recs):
            continue  # nothing changed in this chapter
        tmp = out_p.with_suffix(".tmp")
        with tmp.open("w") as f:
            f.write("link_id\tgloss\tdict_match\td_dict\tlabse_delta\n")
            for rec in recs:
                f.write(f"{rec['link_id']}\t{rec['gloss']}\t{rec['dict_match']}\t{rec['d_dict']}\t"
                        f"{rec['labse_delta']}\n")
        os.replace(tmp, out_p)
        print(f"[dictsub] {ch}: {len(recs)} links, {len(subs)} re-encoded "
              f"({n_ch + 1}/{len(by_ch)}, {time.time() - t0:.0f}s)", flush=True)


def _read_test_links() -> list[dict]:
    with TEST_LINKS.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    for r in rows:
        for k in ("row", "es_key", "en_key", "es_start", "es_end", "en_start", "en_end", "es_freq",
                  "en_freq", "es_subwords", "en_subwords"):
            r[k] = int(r[k])
        for k in ("dist", "dist_abtt", "dist_resid"):
            r[k] = float(r[k])
        r["eflomal"] = r["eflomal"] == "True"
        r["simalign"] = r["simalign"] == "True"
    return rows


# ------------------------------------------------------- stage: report
def word_flag(es_word: str, en_word: str, tok_idx: int) -> str:
    lw = es_word.lower()
    if lw in TITLES_ES:
        return "honorific"
    if lw in NAMES_ES or (es_word[:1].isupper() and tok_idx > 0):
        return "name"
    if lw == en_word.lower():
        return "untranslated"
    if lw in ARCHAIC_ES:
        return "archaic_form"
    if lw in FUNCTION_ES:
        return "function_word"
    return ""


def weighted_quantile(sorted_vals: np.ndarray, weights: np.ndarray, q: float) -> float:
    """Lower weighted quantile of pre-sorted values (integer weights = multiplicities)."""
    cw = np.cumsum(weights)
    return float(sorted_vals[np.searchsorted(cw, q * cw[-1], side="left")])


def gc3(d_al: np.ndarray, sent_al: np.ndarray, d_sh: np.ndarray, sent_sh: np.ndarray,
        rng: np.random.Generator, boot: int = BOOT) -> dict:
    """Median aligned vs shuffled 10th pct; bootstrap over sentences (sent ids)."""
    med, p10 = float(np.median(d_al)), float(np.percentile(d_sh, 10))
    sents, s_al = np.unique(sent_al, return_inverse=True)
    s_sh = np.searchsorted(sents, sent_sh)
    assert np.all(sents[s_sh] == sent_sh), "shuffled draw from a sentence with no aligned link"
    o_al, o_sh = np.argsort(d_al), np.argsort(d_sh)
    da, ds, ga, gs = d_al[o_al], d_sh[o_sh], s_al[o_al], s_sh[o_sh]
    margins = []
    for _ in range(boot):
        # resampling sentences with replacement == weighting each element by its
        # sentence's pick count; weighted quantile on the pre-sorted values
        w = np.bincount(rng.integers(0, len(sents), len(sents)), minlength=len(sents))
        margins.append(weighted_quantile(ds, w[gs], 0.10) - weighted_quantile(da, w[ga], 0.50))
    lo, hi = np.percentile(margins, [2.5, 97.5])
    return dict(median_aligned=round(med, 5), p10_shuffled=round(p10, 5), margin=round(p10 - med, 5),
                margin_ci95=[round(float(lo), 5), round(float(hi), 5)], n_aligned=int(len(d_al)),
                n_shuffled=int(len(d_sh)), n_sentences=int(len(sents)),
                auc=round(auc_greater(d_al, d_sh), 5), passed=bool(med < p10))


def spearman_ci(x, y, rng, boot=BOOT) -> dict:
    from scipy.stats import spearmanr
    x, y = np.asarray(x), np.asarray(y)
    rho = float(spearmanr(x, y)[0])
    bs = []
    for _ in range(boot):
        i = rng.integers(0, len(x), len(x))
        bs.append(spearmanr(x[i], y[i])[0])
    lo, hi = np.nanpercentile(bs, [2.5, 97.5])
    return dict(rho=round(rho, 4), ci95=[round(float(lo), 4), round(float(hi), 4)], n=int(len(x)))


def static_distances(pairs: list[tuple[str, str]]) -> dict:
    from gensim.models import KeyedVectors
    kes = KeyedVectors.load(str(STATIC_ES), mmap="r")
    ken = KeyedVectors.load(str(STATIC_EN), mmap="r")
    W = np.load(STATIC_W)["W"].astype(np.float32)
    ok = [(a, b) for a, b in pairs if a in kes.key_to_index and b in ken.key_to_index]
    if not ok:
        return {}
    X = unit(unit(np.stack([kes[a] for a, _ in ok])) @ W)
    Y = unit(np.stack([ken[b] for _, b in ok]))
    d = 1.0 - np.sum(X * Y, axis=1)
    return dict(zip(ok, d.tolist()))


def _load_dictsub(n_links: int) -> list[dict | None]:
    out: list[dict | None] = [None] * n_links
    for p in sorted(DICTSUB_DIR.glob("*.tsv")):
        with p.open() as f:
            for r in csv.DictReader(f, delimiter="\t"):
                out[int(r["link_id"])] = r
    return out


def _fnum(s):
    return float(s) if s not in ("", "None", None) else None


def cmd_report(args) -> None:
    from scipy.stats import spearmanr
    L, frozen_at = require_freeze()
    meta = json.loads((WORK / "score_meta.json").read_text())
    links = _read_test_links()
    shuf = np.load(TEST_SHUF)
    ds_all, sl_all, lv_all = shuf["dist"], shuf["link"], shuf["level"]
    dsab_all = shuf["dist_abtt"]
    rng = np.random.default_rng(SEED)
    n = len(links)
    d = np.array([r["dist"] for r in links])
    dab = np.array([r["dist_abtt"] for r in links])
    dres = np.array([r["dist_resid"] for r in links])
    ef = np.array([r["eflomal"] for r in links])
    sa = np.array([r["simalign"] for r in links])
    sent_ids = {}
    sent = np.array([sent_ids.setdefault((r["chapter"], r["row"]), len(sent_ids)) for r in links])
    dsub = _load_dictsub(n)
    muse_es = set(load_muse_es_en())
    n_dictsub_missing = sum(1 for i in range(n) if ef[i] and dsub[i] is None)

    # per-link shuffled summary
    sh_mean = np.full(n, np.nan)
    cnt = np.bincount(sl_all, minlength=n)
    sm = np.bincount(sl_all, weights=ds_all, minlength=n)
    sh_mean[cnt > 0] = sm[cnt > 0] / cnt[cnt > 0]

    # ---- G-C3 per link set
    sets = dict(eflomal=ef, simalign=sa, simalign_only=sa & ~ef, both=sa & ef, eflomal_only=ef & ~sa)
    gates = {}
    for name, m in sets.items():
        ms = m[sl_all]
        gates[f"G-C3_{name}"] = gc3(d[m], sent[m], ds_all[ms], sent[sl_all][ms], rng,
                                    boot=BOOT if name in ("eflomal", "simalign") else 200)
    gates["G-C3_eflomal_abtt"] = gc3(dab[ef], sent[ef], dsab_all[ef[sl_all]], sent[sl_all][ef[sl_all]], rng,
                                     boot=200)
    lv_counts = {int(k): int(v) for k, v in zip(*np.unique(lv_all[ef[sl_all]], return_counts=True))}
    # ---- confound check (test eflomal)
    cov = dict(log_es_freq=[math.log1p(r["es_freq"]) for r in links],
               log_en_freq=[math.log1p(r["en_freq"]) for r in links],
               es_subwords=[r["es_subwords"] for r in links], en_subwords=[r["en_subwords"] for r in links])
    confound = {k: round(float(spearmanr(d[ef], np.asarray(v)[ef])[0]), 4) for k, v in cov.items()}
    is_confound = any(abs(v) >= CONFOUND_RHO for v in confound.values())
    rank_col = "mean_dist_resid" if is_confound else "mean_dist"
    rho_centred_abtt = round(float(spearmanr(d[ef], dab[ef])[0]), 4)

    # ---- flags
    flag = [word_flag(r["es_word"], r["en_word"], r["es_key"] % 10_000) for r in links]

    # ---- G-C4 (pair types, eflomal)
    pair_d = defaultdict(list)
    pair_dr = defaultdict(list)
    for i in np.flatnonzero(ef):
        k = (links[i]["es_word"].lower(), links[i]["en_word"].lower())
        pair_d[k].append(d[i])
        pair_dr[k].append(dres[i])
    pairs = [k for k, v in pair_d.items() if len(v) >= MIN_PAIR]
    stat = static_distances(pairs)
    pk = [k for k in pairs if k in stat]
    gc4 = spearman_ci([np.mean(pair_d[k]) for k in pk], [stat[k] for k in pk], rng)
    gc4_resid = spearman_ci([np.mean(pair_dr[k]) for k in pk], [stat[k] for k in pk], rng, boot=200)
    pk_nf = [k for k in pk if not word_flag(k[0], k[1], 1) and k[0] != k[1]]
    gc4_noflag = spearman_ci([np.mean(pair_d[k]) for k in pk_nf], [stat[k] for k in pk_nf], rng, boot=200)
    gc4.update(agree=bool(gc4["rho"] >= AGREE_RHO), n_pair_types_eligible=len(pairs),
               verdict="agree" if gc4["rho"] >= AGREE_RHO else "disagree (a finding, not a failure)")
    gates["G-C4_eflomal_pairtypes"] = gc4
    gates["G-C4_eflomal_pairtypes_residualised"] = gc4_resid
    gates["G-C4_eflomal_pairtypes_names_dropped"] = gc4_noflag
    # SimAlign-only pair types, secondary
    pair_sa = defaultdict(list)
    for i in np.flatnonzero(sa):
        pair_sa[(links[i]["es_word"].lower(), links[i]["en_word"].lower())].append(d[i])
    pk_sa = [k for k, v in pair_sa.items() if len(v) >= MIN_PAIR]
    stat_sa = static_distances(pk_sa)
    pk_sa = [k for k in pk_sa if k in stat_sa]
    gates["G-C4_simalign_pairtypes"] = spearman_ci([np.mean(pair_sa[k]) for k in pk_sa],
                                                   [stat_sa[k] for k in pk_sa], rng, boot=200)

    # ---- dictionary substitution (eflomal)
    dm = [(i, dsub[i]) for i in np.flatnonzero(ef) if dsub[i] is not None and dsub[i]["gloss"]]
    mism = [(i, r) for i, r in dm if r["dict_match"] == "0" and _fnum(r["d_dict"]) is not None
            and not math.isnan(_fnum(r["d_dict"]))]
    gap = np.array([d[i] - float(r["d_dict"]) for i, r in mism])
    lab = np.array([float(r["labse_delta"]) for _, r in mism])
    dict_summary = dict(
        n_eflomal_links_with_gloss=len(dm), share_ormsby_is_muse_gloss=round(
            sum(1 for _, r in dm if r["dict_match"] == "1") / max(1, len(dm)), 4),
        n_mismatch_reencoded=len(mism),
        mismatch_mean_d_ormsby=round(float(np.mean([d[i] for i, _ in mism])), 5) if mism else None,
        mismatch_mean_d_dict=round(float(np.mean([float(r["d_dict"]) for _, r in mism])), 5) if mism else None,
        share_ormsby_farther_than_dict=round(float(np.mean(gap > 0)), 4) if mism else None,
        median_gap=round(float(np.median(gap)), 5) if mism else None,
        labse_mean_delta=round(float(np.mean(lab)), 5) if mism else None,
        labse_share_ormsby_sentence_closer=round(float(np.mean(lab > 0)), 4) if mism else None,
        n_eflomal_links_missing_dictsub=n_dictsub_missing,
        note="gap = d(ES, Ormsby word) - d(ES, MUSE gloss in Ormsby's slot); >0 = Ormsby sits farther "
             "than a dictionary rendering would. labse_delta = sim(ES, EN_orig) - sim(ES, EN_sub).")
    gates["dictionary_substitution"] = dict_summary

    # ---- per-link CSV
    cols = ["chapter", "row", "es_key", "en_key", "es_word", "en_word", "source", "eflomal", "simalign",
            "es_freq", "en_freq", "es_subwords", "en_subwords", "dist", "dist_abtt", "dist_resid",
            "shuf_mean_dist", "dict_gloss", "dict_match", "d_dict", "labse_delta", "flag"]
    with DIST_CSV.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i, r in enumerate(links):
            ds_ = dsub[i] or {}
            w.writerow([r["chapter"], r["row"], r["es_key"], r["en_key"], r["es_word"], r["en_word"],
                        link_source(r["eflomal"], r["simalign"]), r["eflomal"], r["simalign"],
                        r["es_freq"], r["en_freq"], r["es_subwords"], r["en_subwords"],
                        f"{d[i]:.5f}", f"{dab[i]:.5f}", f"{dres[i]:.5f}",
                        "" if np.isnan(sh_mean[i]) else f"{sh_mean[i]:.5f}",
                        ds_.get("gloss", ""), ds_.get("dict_match", ""),
                        "" if _fnum(ds_.get("d_dict")) is None else f"{float(ds_['d_dict']):.5f}",
                        "" if _fnum(ds_.get("labse_delta")) is None else f"{float(ds_['labse_delta']):.5f}",
                        flag[i]])

    # ---- per-word summary (eflomal, ES word form lowercased)
    by_w = defaultdict(list)
    for i in np.flatnonzero(ef):
        by_w[links[i]["es_word"].lower()].append(i)
    field_of = {w: f for f, ws in FIELD_ES.items() for w in ws}
    wrows = []
    for w, ids in by_w.items():
        ids = np.array(ids)
        fl = Counter(flag[i] for i in ids)
        wflag = max((k for k in fl if k), key=lambda k: fl[k], default="")
        if wflag and fl[wflag] / len(ids) < 0.5:
            wflag = ""
        en_c = Counter(links[i]["en_word"].lower() for i in ids)
        gaps = [d[i] - float(dsub[i]["d_dict"]) for i in ids if dsub[i] is not None
                and dsub[i]["dict_match"] == "0" and _fnum(dsub[i]["d_dict"]) is not None]
        matches = [dsub[i]["dict_match"] == "1" for i in ids if dsub[i] is not None and dsub[i]["gloss"]]
        st_pairs = [stat.get((w, links[i]["en_word"].lower())) for i in ids]
        st_pairs = [s for s in st_pairs if s is not None]
        wrows.append(dict(
            es_word=w, n_test=len(ids), mean_dist=float(d[ids].mean()), sd_dist=float(d[ids].std()),
            iqr_dist=float(np.subtract(*np.percentile(d[ids], [75, 25]))),
            mean_dist_resid=float(dres[ids].mean()), mean_dist_abtt=float(dab[ids].mean()),
            mean_shuf_dist=float(np.nanmean(sh_mean[ids])) if np.any(~np.isnan(sh_mean[ids])) else None,
            n_distinct_en=len(en_c), top_en="; ".join(f"{e}:{c}" for e, c in en_c.most_common(4)),
            dict_gloss=next((dsub[i]["gloss"] for i in ids if dsub[i] is not None and dsub[i]["gloss"]), ""),
            share_dict_match=round(float(np.mean(matches)), 3) if matches else None,
            mean_dict_gap=round(float(np.mean(gaps)), 5) if gaps else None,
            mean_static_dist=round(float(np.mean(st_pairs)), 5) if st_pairs else None,
            es_freq=links[ids[0]]["es_freq"], field=field_of.get(w, ""), flag=wflag,
            in_muse=w in muse_es))
    # headline list: >= MIN_OCC test occurrences, unflagged, and a MUSE (modern dictionary)
    # headword -- excludes unlisted early-modern forms; rank_all drops only the MUSE rule
    ranked_all = sorted([r for r in wrows if r["n_test"] >= MIN_OCC and not r["flag"]],
                        key=lambda r: -r[rank_col])
    for k, r in enumerate(ranked_all):
        r["rank_all"] = k + 1
    ranked = [r for r in ranked_all if r["in_muse"]]
    for k, r in enumerate(ranked):
        r["rank_farthest"] = k + 1
    wcols = ["es_word", "rank_farthest", "rank_all", "in_muse", "n_test", "mean_dist", "sd_dist", "iqr_dist", "mean_dist_resid",
             "mean_dist_abtt", "mean_shuf_dist", "n_distinct_en", "top_en", "dict_gloss", "share_dict_match",
             "mean_dict_gap", "mean_static_dist", "es_freq", "field", "flag"]
    wrows.sort(key=lambda r: (r.get("rank_farthest") or 10 ** 9, -r["n_test"]))
    with WORDS_CSV.open("w", newline="", encoding="utf-8") as f:
        w_ = csv.DictWriter(f, fieldnames=wcols, extrasaction="ignore")
        w_.writeheader()
        for r in wrows:
            w_.writerow({k: (f"{v:.5f}" if isinstance(v, float) else ("" if v is None else v))
                         for k, v in r.items()})

    # ---- examples (farthest / median / nearest occurrence) for the top words + field
    tok_cache = {}

    def sent_pair(i):
        r = links[i]
        if r["chapter"] not in tok_cache:
            tok_cache[r["chapter"]] = json.loads((TOK_DIR / f"{r['chapter']}.json").read_text(encoding="utf-8"))
        row = tok_cache[r["chapter"]][r["row"]]
        return dict(chapter=r["chapter"], row=r["row"], es_text=row["es_text"], en_text=row["en_text"],
                    es_span=[r["es_start"], r["es_end"]], en_span=[r["en_start"], r["en_end"]],
                    es_word=r["es_word"], en_word=r["en_word"], dist=round(float(d[i]), 5),
                    dist_resid=round(float(dres[i]), 5),
                    dict_gloss=(dsub[i] or {}).get("gloss", ""),
                    d_dict=_fnum((dsub[i] or {}).get("d_dict")))

    def examples(w):
        ids = sorted(by_w[w], key=lambda i: -d[i])
        picks = [("farthest", ids[0]), ("median", ids[len(ids) // 2]), ("nearest", ids[-1])]
        return [dict(kind=k, **sent_pair(i)) for k, i in picks]

    top = ranked[:args.top]
    field_rows = [r for r in wrows if r["field"] and r["n_test"] >= 3]
    ex = dict(status=PROVISIONAL, layer=L, rank_by=rank_col, csv=_rel(WORDS_CSV),
              farthest=[dict(word=r["es_word"], rank=r["rank_farthest"], n_test=r["n_test"],
                             mean_dist=round(r["mean_dist"], 5), mean_dist_resid=round(r["mean_dist_resid"], 5),
                             top_en=r["top_en"], examples=examples(r["es_word"])) for r in top],
              nearest=[dict(word=r["es_word"], rank=r["rank_farthest"], n_test=r["n_test"],
                            mean_dist=round(r["mean_dist"], 5), top_en=r["top_en"],
                            examples=examples(r["es_word"])) for r in ranked[-10:]],
              field={f: [dict(word=r["es_word"], n_test=r["n_test"], rank=r.get("rank_farthest"),
                              n_ranked=len(ranked), mean_dist=round(r["mean_dist"], 5),
                              mean_dist_resid=round(r["mean_dist_resid"], 5), top_en=r["top_en"],
                              mean_dict_gap=r["mean_dict_gap"], examples=examples(r["es_word"]))
                         for r in field_rows if r["field"] == f] for f in FIELD_ES},
              layer_curve=_rel(CURVE_CSV))
    EXAMPLES_JSON.write_text(json.dumps(ex, indent=1, ensure_ascii=False))

    # ---- sidecars
    flag_counts = Counter(f for f in flag if f)
    curve_side = json.loads(CURVE_CSV.with_suffix(".provenance.json").read_text())
    vec_files = sorted(VEC_DIR.glob("*.npz"))
    vh = hashlib.sha256()
    for p in vec_files:
        vh.update(p.name.encode() + _sha(p).encode())
    common = dict(
        timestamp=_now(), git_hash=_git("rev-parse", "HEAD"), git_dirty=bool(_git("status", "--porcelain")),
        script=_rel(Path(__file__)), argv=sys.argv, interpreter=sys.executable, status=PROVISIONAL,
        embeddings=[dict(path=_rel(VEC_DIR), n_files=len(vec_files), combined_sha256=vh.hexdigest(),
                         model="xlm-roberta-base (models/hf/manifest.json pinned)",
                         ctx_manifest=_fileinfo(CTX_MANIFEST)),
                    dict(static_es=_fileinfo(STATIC_ES, sha=False), static_en=_fileinfo(STATIC_EN, sha=False),
                         W=_fileinfo(STATIC_W), note="G-C4 static ESmod->ENmod only")],
        corpus=dict(index=_fileinfo(INDEX_TSV), tokens=_rel(TOK_DIR), split="TEST chapters only",
                    n_test_chapters=len({r["chapter"] for r in links})),
        seed_dictionary=_fileinfo(MUSE_DICT),
        versions=dict(numpy=np.__version__))
    try:
        import gensim, scipy
        common["versions"].update(gensim=gensim.__version__, scipy=scipy.__version__)
    except ImportError:
        pass
    extra = dict(directive="", variant_tag="contextual XLM-R-base (12.5; not A/B/C)",
                 frozen_layer=L, frozen_at=frozen_at, scored_at=meta["scored_at"],
                 layer_curve_sidecar=_rel(CURVE_CSV.with_suffix(".provenance.json")),
                 dev_criterion_at_frozen_layer=curve_side["extra"]["criterion"],
                 truncation_fallback_tokens_total=curve_side["extra"]["truncation_fallback_tokens_total"],
                 test_links_dropped_fallback=meta["n_dropped_fallback"],
                 dev_links_dropped_fallback=curve_side["extra"]["dev_links_dropped_fallback"],
                 gates=gates, confound_spearman_test_eflomal=confound, confound_flag=is_confound,
                 word_rank_by=rank_col, rho_centred_vs_abtt_eflomal=rho_centred_abtt,
                 shuffled_bin_level_counts_eflomal=lv_counts,
                 flag_counts_links=dict(flag_counts),
                 names_filter=dict(titles=sorted(TITLES_ES), names=sorted(NAMES_ES),
                                   archaic=sorted(ARCHAIC_ES), function=sorted(FUNCTION_ES),
                                   rules="honorific list; name list or capitalised non-initial ES token; "
                                         "ES form == EN form (untranslated); archaic-form list; function-word "
                                         "list. Word "
                                         "flagged if >=50% of its links are. rank_farthest additionally "
                                         "requires a MUSE es headword (modern dictionary item); rank_all "
                                         "does not."),
                 field_lists=FIELD_ES, min_occ_rank=MIN_OCC, min_pair_types=MIN_PAIR,
                 gate_source="the project plan 12.5 item 6 + next_steps.md (committed ecc4387)",
                 output_name_note="directive text names ctx_quixote_drift.csv; Controller task named "
                                  "ctx_quixote_distance.csv (per-link) + ctx_quixote_words.csv (per-word) -- "
                                  "Controller names used")
    for path in (DIST_CSV, WORDS_CSV):
        side = dict(common, extra=extra)
        path.with_suffix(".provenance.json").write_text(json.dumps(side, indent=1, ensure_ascii=False))
    (EXAMPLES_JSON.with_suffix(".provenance.json")).write_text(json.dumps(
        dict(common, extra=dict(directive="", frozen_layer=L, derived_from=[_rel(DIST_CSV), _rel(WORDS_CSV)])),
        indent=1, ensure_ascii=False))
    print(json.dumps(dict(layer=L, gates=gates, confound=confound, rank_by=rank_col,
                          rho_centred_abtt=rho_centred_abtt, levels=lv_counts, flags=dict(flag_counts)),
                     indent=1, ensure_ascii=False))
    print("[report] top farthest:")
    for r in ranked[:25]:
        print(f"  {r['rank_farthest']:3d} {r['es_word']:<14} n={r['n_test']:<4} d={r['mean_dist']:.4f} "
              f"res={r['mean_dist_resid']:+.4f} gap={r['mean_dict_gap']} en={r['top_en']}")
    print("[report] nearest:")
    for r in ranked[-8:]:
        print(f"  {r['rank_farthest']:3d} {r['es_word']:<14} n={r['n_test']:<4} d={r['mean_dist']:.4f} "
              f"en={r['top_en']}")
    print("[report] field:")
    for r in field_rows:
        print(f"  [{r['field']}] {r['es_word']:<12} n={r['n_test']:<4} rank={r.get('rank_farthest')}/"
              f"{len(ranked)} d={r['mean_dist']:.4f} res={r['mean_dist_resid']:+.4f} en={r['top_en']}")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("select")
    p.add_argument("--force", action="store_true")
    sub.add_parser("score")
    p = sub.add_parser("dictsub")
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--batch", type=int, default=32)
    p = sub.add_parser("report")
    p.add_argument("--top", type=int, default=30)
    args = ap.parse_args(argv)
    dict(select=cmd_select, score=cmd_score, dictsub=cmd_dictsub, report=cmd_report)[args.cmd](args)


if __name__ == "__main__":
    main()
