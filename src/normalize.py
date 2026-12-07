"""Early-modern spelling normaliser.

Two layers, one function used identically on the EN1600 corpus side and at
Quixote lookup time:

  L1  deterministic typographic rules: long-s, ligatures, macron/tilde
      expansion, ``vv``->``w``, ``&``/``&c``, damaged-token dropping, plus
      *lexicon-guarded* u/v and i/j swaps (``loue->love``, ``vpon->upon``,
      ``iudge->judge``). A swap is accepted only if the result is a modern
      word, so ``true``/``virtue`` are never touched.
  L2  MorphAdorner EME variant->standard spelling table (Northwestern,
      ``data/ememergedspellingpairs.tab``), applied only to types that are not
      themselves attested modern words (the raw table maps e.g. ``an->and``,
      ``form->from``, ``ye->the`` context-freely; unguarded it corrupts
      modern text).

Modern reference (the guard) = MorphAdorner table *values* (standard forms) U
text8 vocabulary (count >= 10). Never the Quixote text. (MorphAdorner's
``standardspellings.txt`` lists all known spellings incl. variants, so it is
fetched but not used as the guard.)

Entry points
  normalize_token(tok, lang="en") -> str        one word (may return "" or two words)
  normalize_text(text, lang="en") -> str        str->str, drop-in for preprocess.py
                                                  ``--normalizer normalize:normalize_en``
  normalize_en / normalize_es                    the two str->str hooks

CLI
  python src/normalize.py fetch     download + checksum the MorphAdorner tables
  python src/normalize.py build     build data/clean/normalize/{en_table,en_modern}
  python src/normalize.py stats     EN1600 type-count drop + G-E2 OOV (writes cache)
  python src/normalize.py demo WORD...

Limitations (docs): context-free (no POS disambiguation), so genuinely
ambiguous forms (ye, doe, bee) follow a small fixed override list; tokens
containing ``^`` (TCP-damaged glyphs) are dropped, not repaired; British/
American variants (honor/honour) are NOT unified when both are modern words.
ES side is a small hand seed list only (ES1600 / IMPACT-es lexicon is 
on hold).
"""
from __future__ import annotations

import collections
import hashlib
import itertools
import json
import re
import sys
import unicodedata
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_CLEAN, DATA_RAW, ensure_dir  # noqa: E402

MA_URL = "https://morphadorner.northwestern.edu/morphadorner/download/morphadorner-2.0.1.zip"
MA_DIR = DATA_RAW / "era" / "tables" / "morphadorner"
MA_FILES = ("data/ememergedspellingpairs.tab", "data/standardspellings.txt")
TEXT8 = DATA_RAW / "probe" / "text8"
OUT_DIR = DATA_CLEAN / "normalize"
TABLE_TSV = OUT_DIR / "en_table.tsv"
MODERN_TXT = OUT_DIR / "en_modern.txt"

# One "word" = a run of letters, with '^' (TCP damaged-glyph marker) kept inside
# so a damaged word is seen whole instead of being split into fragments.
WORD_RE = re.compile(r"(?:[^\W\d_]|\^)+", re.UNICODE)

# --- L1 typographic ---------------------------------------------------------
_LIGATURES = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi",
              "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st",
              "æ": "ae", "œ": "oe", "Æ": "ae", "Œ": "oe"}
_LONG_S = {"ſ": "s", "ʃ": "s"}
_MACRON = {"̄", "̃", "̅", "̃"}  # macron, tilde, overline
_VOWELS = "aeiou"

# Small fixed overrides for context-free-ambiguous EM function words whose
# modern-homograph would otherwise block the table (doe = do, bee = be ...).
EN_OVERRIDES = {"doe": "do", "goe": "go", "bee": "be", "wee": "we", "hee": "he",
                "shee": "she", "mee": "me", "vs": "us", "vp": "up"}


def _l1_typographic(w: str) -> tuple[str, bool]:
    """ſ, ligatures, macron/tilde marks; returns (form, had_macron)."""
    if w.isascii():
        return w, False
    for a, b in _LONG_S.items():
        w = w.replace(a, b)
    for a, b in _LIGATURES.items():
        w = w.replace(a, b)
    d = unicodedata.normalize("NFD", w)
    had = any(ch in _MACRON for ch in d)
    d = "".join(ch for ch in d if ch not in _MACRON)
    # drop remaining combining marks (acute/grave/diaeresis): "é" -> "e"
    d = "".join(ch for ch in d if not unicodedata.combining(ch))
    return unicodedata.normalize("NFC", d), had


def _macron_variants(base: str, raw: str) -> list[str]:
    """cōmon -> comon -> {common, conon...}: re-insert n/m after each marked vowel."""
    d = unicodedata.normalize("NFD", raw)
    # positions (in the mark-stripped string) of vowels carrying a macron/tilde
    pos, i = [], 0
    for ch in d:
        if unicodedata.combining(ch):
            if ch in _MACRON and i > 0:
                pos.append(i - 1)
            continue
        i += 1
    if not pos or len(pos) > 3:
        return []
    out = []
    for combo in itertools.product("nm", repeat=len(pos)):
        chars = list(base)
        for p, ins in sorted(zip(pos, combo), reverse=True):
            chars.insert(p + 1, ins)
        out.append("".join(chars))
    return out


def _swap_variants(w: str, max_flips: int = 3, max_pos: int = 12):
    """u<->v and i<->j flips, fewest flips first (positions capped for cost)."""
    pos = [i for i, ch in enumerate(w) if ch in "uvij"][:max_pos]
    flip = {"u": "v", "v": "u", "i": "j", "j": "i"}
    for k in range(1, max_flips + 1):
        for idx in itertools.combinations(pos, k):
            chars = list(w)
            for i in idx:
                chars[i] = flip[chars[i]]
            yield "".join(chars)


# --- resources ---------------------------------------------------------------
class _Res:
    table: dict[str, str] | None = None
    modern: set[str] | None = None


_R = _Res()


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def fetch_tables(force: bool = False) -> dict:
    """Download the MorphAdorner zip (88 MB), extract the two data files, write manifest."""
    import urllib.request
    import zipfile

    ensure_dir(MA_DIR)
    man = MA_DIR / "manifest.json"
    if man.exists() and not force and all((MA_DIR / Path(f).name).exists() for f in MA_FILES):
        return json.loads(man.read_text())
    zp = MA_DIR / "morphadorner-2.0.1.zip"
    urllib.request.urlretrieve(MA_URL, zp)
    with zipfile.ZipFile(zp) as z:
        for f in MA_FILES:
            (MA_DIR / Path(f).name).write_bytes(z.read(f))
    info = {"source_url": MA_URL, "zip_bytes": zp.stat().st_size, "zip_sha256": sha256_file(zp),
            "files": {Path(f).name: {"bytes": (MA_DIR / Path(f).name).stat().st_size,
                                     "sha256": sha256_file(MA_DIR / Path(f).name)} for f in MA_FILES},
            "licence": "MorphAdorner 2.0.1, Northwestern University (NCSA open-source licence per project site; confirm before redistribution)",
            "use": "EME variant->standard spelling pairs (L2) + standard spellings (modern guard)"}
    man.write_text(json.dumps(info, indent=2))
    zp.unlink()  # keep only the two extracted files
    return info


def build_tables() -> tuple[dict[str, str], set[str]]:
    """Clean MorphAdorner pairs -> lowercase alpha-key table; modern guard set."""
    fetch_tables()
    votes: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for line in open(MA_DIR / "ememergedspellingpairs.tab", encoding="utf-8-sig"):
        p = line.rstrip("\n").split("\t")
        if len(p) < 2:
            continue
        k = p[0].lower().lstrip("⁏")
        v = p[1].lower().lstrip("⁏")
        v = "".join(_l1_typographic(v)[0].split())
        if not re.fullmatch(r"[a-z]+", k) or not re.fullmatch(r"[a-z]+", v) or k == v:
            continue  # alpha-only: apostrophe/hyphen/space values would split at tokenisation
        if v == k + "m":  # Latin accusative (sua->suam, illa->illam): not a spelling variant
            continue
        votes[k][v] += 1
    table = {}
    for k, c in votes.items():
        best = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        table[k] = best
    # NB standardspellings.txt is the list of ALL known spellings (it contains
    # loue, vpon), so it is not a modern guard. Guard = table values (standard
    # forms) U text8 vocabulary with count >= 10.
    modern = {v for v in table.values() if re.fullmatch(r"[a-z]+", v)}
    if TEXT8.exists():
        cnt = collections.Counter(TEXT8.read_text().split())
        modern |= {w for w, n in cnt.items() if n >= 10 and len(w) >= 2}
    ensure_dir(OUT_DIR)
    with open(TABLE_TSV, "w") as f:
        for k in sorted(table):
            f.write(f"{k}\t{table[k]}\n")
    MODERN_TXT.write_text("\n".join(sorted(modern)) + "\n")
    return table, modern


def _load() -> None:
    if _R.table is not None:
        return
    if TABLE_TSV.exists() and MODERN_TXT.exists():
        _R.table = dict(l.rstrip("\n").split("\t") for l in open(TABLE_TSV))
        _R.modern = {l.strip() for l in open(MODERN_TXT)}
    else:
        _R.table, _R.modern = build_tables()


def load_resources(table: dict | None = None, modern: set | None = None) -> None:
    """Testing hook: inject tables (e.g. L1-only ablation with table={})."""
    _load()
    if table is not None:
        _R.table = table
    if modern is not None:
        _R.modern = modern
    _en_cached.cache_clear()


# --- core --------------------------------------------------------------------
@lru_cache(maxsize=4_000_000)
def _en_cached(w: str, use_table: bool = True) -> str:
    _load()
    table, modern = _R.table, _R.modern
    if "^" in w:
        return ""  # TCP-damaged word: dropped, not guessed
    raw_lower = w.lower()
    form, had_macron = _l1_typographic(raw_lower)
    if not form:
        return ""
    if form in EN_OVERRIDES and use_table:
        return EN_OVERRIDES[form]
    # candidate forms, most conservative first
    cands = [form]
    if had_macron:
        cands += _macron_variants(form, raw_lower)
    base = form.replace("vv", "w").replace("uu", "w") if ("vv" in form or "uu" in form) else form
    if base != form:
        cands.append(base)
    for b in list(cands):
        if len(b) >= 2:
            cands.extend(_swap_variants(b))
    seen = []
    for c in cands:  # pass 1: purely typographic/positional fix that lands on a modern word
        if c not in seen:
            seen.append(c)
            if c in modern:
                return c
    if use_table:  # pass 2: MorphAdorner variant table (context-free majority vote)
        for c in seen:
            if len(c) >= 3 and c in table:
                return table[c]
    # nothing lexical: keep the deterministic typographic form (vv->w applied)
    return base


def normalize_token(tok: str, lang: str = "en", use_table: bool = True) -> str:
    if lang == "es":
        return _es_token(tok)
    return _en_cached(tok, use_table)


_AMP_C = re.compile(r"&\s*c\b\.?", re.IGNORECASE)


def normalize_text(text: str, lang: str = "en") -> str:
    """str -> str. Non-word text passes through; words are normalised."""
    if lang == "en":
        text = _AMP_C.sub(" etc ", text).replace("&", " and ")
    fn = _es_token if lang == "es" else _en_cached
    return WORD_RE.sub(lambda m: fn(m.group(0)), text)


def normalize_en(text: str) -> str:
    return normalize_text(text, "en")


def normalize_es(text: str) -> str:
    return normalize_text(text, "es")


# --- ES seed --------
ES_SEED = {
    "dello": "de ello", "della": "de ella", "dellas": "de ellas", "dellos": "de ellos",
    "desto": "de esto", "desta": "de esta", "destas": "de estas", "destos": "de estos",
    "deste": "de este", "dese": "de ese", "desa": "de esa", "desotro": "de otro",
    "aquesto": "esto", "aquesta": "esta", "aquese": "ese", "aquesa": "esa",
    "fermosa": "hermosa", "fermoso": "hermoso", "fermosura": "hermosura",
    "fablar": "hablar", "fazer": "hacer", "hazer": "hacer", "fazienda": "hacienda",
    "fijo": "hijo", "fija": "hija", "fizo": "hizo", "farto": "harto",
    "agora": "ahora", "ansi": "asi", "ansí": "así", "mesmo": "mismo", "mesma": "misma",
    "muger": "mujer", "mugeres": "mujeres", "dixo": "dijo", "dixe": "dije",
    "yglesia": "iglesia", "ymaginar": "imaginar", "quando": "cuando", "quanto": "cuanto",
    "qual": "cual", "quatro": "cuatro", "cuasi": "casi", "estotro": "este otro",
    "truxo": "trajo", "assi": "asi",
}
ES_SEED = {k: v for k, v in ES_SEED.items() if k != v}


def _es_token(w: str) -> str:
    if "^" in w:
        return ""
    w = w.lower().replace("\u017f", "s").replace("\u00e7", "z")  # long-s, cedilla
    return ES_SEED.get(w, w)


# --- CLI: stats --------------------------------
def _count_file(path: str) -> dict:
    c: collections.Counter = collections.Counter()
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            c.update(m.lower() for m in WORD_RE.findall(_AMP_C.sub(" etc ", line).replace("&", " and ")))
    return c


def wordcounts_en1600(cache: Path | None = None) -> collections.Counter:
    """Whole-word counts of EN1600 (keeps '^' words intact). Cached as TSV."""
    import glob
    from multiprocessing import Pool

    cache = cache or (OUT_DIR / "en1600_wordcounts.tsv")
    if cache.exists():
        c = collections.Counter()
        for l in open(cache, encoding="utf-8"):
            w, n = l.rstrip("\n").split("\t")
            c[w] = int(n)
        return c
    files = sorted(glob.glob(str(DATA_RAW / "era" / "en1600" / "texts" / "*.txt")))
    total: collections.Counter = collections.Counter()
    with Pool(32) as p:
        for c in p.imap_unordered(_count_file, files, chunksize=32):
            total.update(c)
    ensure_dir(OUT_DIR)
    with open(cache, "w", encoding="utf-8") as f:
        for w, n in total.most_common():
            f.write(f"{w}\t{n}\n")
    return total


def quixote_en_tokens() -> list[str]:
    """Ormsby EN Quixote (PG 996) body text -> whole words (pre-normalisation)."""
    txt = (DATA_RAW / "poc" / "pg996.txt").read_text(encoding="utf-8", errors="replace")
    a = txt.find("*** START")
    b = txt.find("*** END")
    txt = txt[(txt.find("\n", a) if a >= 0 else 0): (b if b > 0 else len(txt))]
    return [m.lower() for m in WORD_RE.findall(txt)]


def _split_tokens(text_or_words: str) -> list[str]:
    return [t for t in re.findall(r"[^\W\d_]+", text_or_words, flags=re.UNICODE)]


def stats(min_count: int = 5) -> dict:
    """Type-count drop and G-E2 OOV. All counts on lowercase alpha tokens.

    Baseline = what preprocess.py yields with no normaliser (TOKEN_RE splits
    '^' words into fragments). Stages: damage-drop only, L1 only, L1+L2.
    """
    _load()
    words = wordcounts_en1600()

    def vocab(map_fn) -> collections.Counter:
        out: collections.Counter = collections.Counter()
        for w, n in words.items():
            for t in _split_tokens(map_fn(w)):
                out[t] += n
        return out

    base = collections.Counter()
    for w, n in words.items():
        for t in re.findall(r"[^\W\d_]+", w):
            base[t] += n
    no_damage = collections.Counter({w: n for w, n in words.items() if "^" not in w})
    l1 = vocab(lambda w: _en_cached_noTable(w))
    full = vocab(lambda w: _en_cached(w))

    def types(c, mc=1):
        return sum(1 for n in c.values() if n >= mc)

    res = {"tokens_baseline": sum(base.values()), "tokens_full": sum(full.values())}
    for name, c in (("baseline", base), ("damage_drop_only", no_damage), ("L1_only", l1), ("L1+L2", full)):
        res[f"types_{name}"] = types(c)
        res[f"types_{name}_min{min_count}"] = types(c, min_count)
    for mc in (1, min_count):
        k = "" if mc == 1 else f"_min{min_count}"
        b = res[f"types_baseline{k}"]
        res[f"drop_damage_only{k}"] = 1 - res[f"types_damage_drop_only{k}"] / b
        res[f"drop_L1_only{k}"] = 1 - res[f"types_L1_only{k}"] / b
        res[f"drop_full{k}"] = 1 - res[f"types_L1+L2{k}"] / b

    # G-E2: Quixote-EN OOV vs corpus vocab (count >= min_count), token and type level
    qraw = quixote_en_tokens()
    qbase_toks = [t for w in qraw for t in re.findall(r"[^\W\d_]+", w)]
    qnorm_toks = [t for w in qraw for t in _split_tokens(_en_cached(w))]
    qL1_toks = [t for w in qraw for t in _split_tokens(_en_cached_noTable(w))]

    def oov(qtoks, vocab_counter):
        v = {w for w, n in vocab_counter.items() if n >= min_count}
        tok = sum(1 for t in qtoks if t not in v) / len(qtoks)
        ty = set(qtoks)
        return tok, sum(1 for t in ty if t not in v) / len(ty)

    res["quixote_tokens"] = len(qbase_toks)
    res["OOV_token_baseline"], res["OOV_type_baseline"] = oov(qbase_toks, base)
    res["OOV_token_L1"], res["OOV_type_L1"] = oov(qL1_toks, l1)
    res["OOV_token_full"], res["OOV_type_full"] = oov(qnorm_toks, full)
    return res


def _en_cached_noTable(w: str) -> str:
    return _en_cached(w, False)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "demo"
    if cmd == "fetch":
        print(json.dumps(fetch_tables(force="--force" in sys.argv), indent=2))
    elif cmd == "build":
        t, m = build_tables()
        print(f"table {len(t)} entries, modern {len(m)} words -> {OUT_DIR}")
    elif cmd == "stats":
        print(json.dumps(stats(), indent=2))
    else:
        for w in sys.argv[2:]:
            print(w, "->", normalize_text(w))
