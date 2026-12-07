"""— corpus preprocessing: raw dump/plain text -> one-sentence-per-line
tokenized corpus in `data/clean/` + a stats JSON (tokens, types, vocab@min_count).

Handles two input formats:
  * `wiki`  — a Wikipedia `pages-articles.xml.bz2` dump (namespace-0 articles,
              markup stripped with `gensim.corpora.wikicorpus.filter_wiki`);
  * `text`  — any plain-text file (used for the text8 sanity probe, and for the
              era-track cells later).

Normalisation hook: `--normalizer module:function` loads a
`Callable[[str], str]` applied to each document's *text* before tokenization,
so `src/normalize.py`'s early-modern normaliser can be plugged in unchanged:

    --normalizer normalize:normalize_en_early_modern

Examples
--------
    python -u src/preprocess.py --format wiki \
        --input data/raw/wiki/eswiki-latest-pages-articles.xml.bz2 \
        --output data/clean/eswiki.txt --lang es --workers 30

    python -u src/preprocess.py --format text \
        --input data/raw/probe/text8 --output data/clean/text8.txt --lang en
"""
from __future__ import annotations

import argparse
import bz2
import hashlib
import importlib
import json
import multiprocessing as mp
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import DATA_CLEAN, REPO_ROOT, ensure_dir  # noqa: E402

# Unicode letter runs; digits and underscores are not word characters here, so
# "año" and "naïve" survive while "1998" is dropped (standard word2vec wiki prep).
TOKEN_RE = re.compile(r"[^\W\d_]+", re.UNICODE)

# — Devanagari (Hindi). TOKEN_RE above shreds Hindi: vowel signs, virama and
# nukta are combining marks (Mc/Mn), not \w, so "हिन्दी" -> ['ह','न','द']. Here a
# token is a run of Devanagari letters AND marks (U+0900-0963, U+0971-097F);
# danda/double danda (U+0964/5), Devanagari digits (U+0966-096F) and the
# abbreviation sign (U+0970) are separators. Latin-script words are dropped
#. Text is NFC-normalised first, which
# makes precomposed nukta letters (U+0958-095F, composition exclusions) and
# base+nukta sequences identical; ZWJ/ZWNJ are removed. Nukta and
# chandrabindu/anusvara are otherwise KEPT (not merged) so tokens match MUSE hi
# and wiki.hi.align.vec keys.
DEVA_TOKEN_RE = re.compile(r"[ऀ-ॣॱ-ॿ]+")
_ZW_RE = re.compile(r"[​-‍⁠﻿]")
SCRIPT_TOKEN_RE = {"latin": TOKEN_RE, "devanagari": DEVA_TOKEN_RE}

MIN_COUNTS = (1, 5, 10, 20, 50, 100)

# --- worker globals (set by _init_worker) ---------------------------------
_NORMALIZER: Callable[[str], str] | None = None
_MIN_LEN = 1
_MAX_LEN = 30
_LOWER = True
_STRIP_WIKI = True
_SCRIPT = "latin"


def identity(text: str) -> str:
    """Default normaliser: no-op. replaces this via --normalizer."""
    return text


def load_normalizer(spec: str | None) -> Callable[[str], str]:
    """Resolve 'module:function' (or None) to a Callable[[str], str]."""
    if not spec:
        return identity
    if ":" not in spec:
        raise ValueError(f"--normalizer must be 'module:function', got {spec!r}")
    mod_name, func_name = spec.split(":", 1)
    mod = importlib.import_module(mod_name)
    fn = getattr(mod, func_name)
    if not callable(fn):
        raise TypeError(f"{spec} is not callable")
    return fn


def tokenize(text: str, min_len: int = 1, max_len: int = 30, lower: bool = True,
             script: str = "latin") -> List[str]:
    if script == "devanagari":
        import unicodedata
        text = unicodedata.normalize("NFC", _ZW_RE.sub("", text))
    if lower:
        text = text.lower()
    rx = SCRIPT_TOKEN_RE[script]
    return [t for t in rx.findall(text) if min_len <= len(t) <= max_len]


# --- parallel document processing -----------------------------------------
def _init_worker(norm_spec, min_len, max_len, lower, strip_wiki, script="latin"):
    global _NORMALIZER, _MIN_LEN, _MAX_LEN, _LOWER, _STRIP_WIKI, _SCRIPT
    _NORMALIZER = load_normalizer(norm_spec)
    _MIN_LEN, _MAX_LEN, _LOWER, _STRIP_WIKI = min_len, max_len, lower, strip_wiki
    _SCRIPT = script


def _process_chunk(docs: List[str]) -> Tuple[str, Counter, int, int]:
    """Clean+tokenize a chunk of documents in a worker.

    Returns (text blob of one doc per line, local Counter, n_docs_kept, n_tokens).
    """
    if _STRIP_WIKI:
        from gensim.corpora.wikicorpus import filter_wiki

    out_lines: List[str] = []
    counter: Counter = Counter()
    n_tokens = 0
    for doc in docs:
        if _STRIP_WIKI:
            try:
                doc = filter_wiki(NS_LINK_RE.sub(" ", doc))
            except Exception:  # isolated malformed article -> skip this doc only
                continue
        doc = _NORMALIZER(doc)
        toks = tokenize(doc, _MIN_LEN, _MAX_LEN, _LOWER, _SCRIPT)
        if not toks:
            continue
        counter.update(toks)
        n_tokens += len(toks)
        out_lines.append(" ".join(toks))
    return ("\n".join(out_lines) + "\n" if out_lines else ""), counter, len(out_lines), n_tokens


# --- input readers ---------------------------------------------------------
REDIRECT_RE = re.compile(r"^\s*#\s*(redirect|redirección|redireccion|अनुप्रेषित|पुनर्निर्देशित)",
                         re.IGNORECASE)

# Namespace links whose *text* would otherwise survive filter_wiki and pollute
# the corpus (e.g. "categoría" was the 17th most frequent eswiki token before
# this strip). Removed before markup filtering, EN and ES alike.
NS_LINK_RE = re.compile(
    r"\[\[\s*(?:category|categor[ií]a|file|image|archivo|imagen|media|"
    r"anexo|wikipedia|help|ayuda|template|plantilla|"
    r"श्रेणी|चित्र|फ़ाइल|फाइल|साँचा|सांचा|विकिपीडिया|सहायता)\s*:[^\[\]]*\]\]",
    re.IGNORECASE)


def iter_wiki_articles(path: Path, min_chars: int = 200) -> Iterator[str]:
    """Namespace-0 article wikitext from a pages-articles dump, redirects dropped."""
    from gensim.corpora.wikicorpus import extract_pages

    fh = bz2.open(str(path), "rb") if path.suffix == ".bz2" else open(path, "rb")
    with fh:
        for _title, text, _pageid in extract_pages(fh, filter_namespaces=("0",)):
            if not text or len(text) < min_chars:
                continue
            if REDIRECT_RE.match(text):
                continue
            yield text


def iter_text_lines(path: Path, chars_per_doc: int = 100_000) -> Iterator[str]:
    """Plain text, re-chunked into fixed-size pseudo-documents (text8 is one line)."""
    opener = bz2.open if path.suffix == ".bz2" else open
    with opener(str(path), "rt", encoding="utf-8", errors="replace") as fh:
        buf: List[str] = []
        size = 0
        for line in fh:
            while len(line) > chars_per_doc:
                cut = line.rfind(" ", 0, chars_per_doc) or chars_per_doc
                yield line[:cut]
                line = line[cut:]
            buf.append(line)
            size += len(line)
            if size >= chars_per_doc:
                yield "".join(buf)
                buf, size = [], 0
        if buf:
            yield "".join(buf)


def iter_text_dir(path: Path, pattern: str = "*.txt",
                  chars_per_doc: int = 100_000) -> Iterator[str]:
    """Every file under a directory as documents.

    Each file is read whole and re-chunked to `chars_per_doc` pseudo-documents so
    a 40 MB book does not become one worker task. Files are visited in sorted
    order for reproducibility.
    """
    files = sorted(p for p in path.rglob(pattern) if p.is_file())
    if not files:
        raise SystemExit(f"ABORT: no files matching {pattern!r} under {path}")
    for fp in files:
        opener = bz2.open if fp.suffix == ".bz2" else open
        with opener(str(fp), "rt", encoding="utf-8", errors="replace") as fh:
            buf: List[str] = []
            size = 0
            for line in fh:
                buf.append(line)
                size += len(line)
                if size >= chars_per_doc:
                    yield "".join(buf)
                    buf, size = [], 0
            if buf:
                yield "".join(buf)


def iter_lines_as_docs(path: Path, pattern: str = "*.txt",
                       drop_edges: bool = False) -> Iterator[str]:
    """every non-empty line is one document (IndicCorp v2 is paragraph-per-
    line). `path` is a file or a directory (sorted `pattern` files). With
    `drop_edges`, the first and last line of each file are skipped: the files are
    HTTP byte-range slices, so both edges may be cut mid-line / mid-character."""
    files = [path] if path.is_file() else sorted(p for p in path.rglob(pattern) if p.is_file())
    if not files:
        raise SystemExit(f"ABORT: no files matching {pattern!r} under {path}")
    for fp in files:
        with open(fp, "rt", encoding="utf-8", errors="replace") as fh:
            prev = None
            first = True
            for line in fh:
                if prev is not None and not (drop_edges and first):
                    if prev.strip():
                        yield prev
                if prev is not None:
                    first = False
                prev = line
            if prev is not None and not drop_edges and prev.strip():
                yield prev


def chunked(it: Iterable[str], n: int) -> Iterator[List[str]]:
    batch: List[str] = []
    for item in it:
        batch.append(item)
        if len(batch) >= n:
            yield batch
            batch = []
    if batch:
        yield batch


def sha256_file(path: Path, bufsize: int = 16 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while chunk := fh.read(bufsize):
            h.update(chunk)
    return h.hexdigest()


# --- main ------------------------------------------------------------------
def run(args) -> dict:
    inp = Path(args.input)
    if not inp.is_absolute():
        inp = REPO_ROOT / inp
    out = Path(args.output)
    if not out.is_absolute():
        out = REPO_ROOT / out
    ensure_dir(out.parent)
    if not inp.exists():
        raise SystemExit(f"FATAL: input not found: {inp}")

    if args.format == "wiki":
        docs = iter_wiki_articles(inp, min_chars=args.min_article_chars)
    elif args.format == "textdir":
        docs = iter_text_dir(inp, pattern=args.file_pattern)
    elif args.format == "lines":
        docs = iter_lines_as_docs(inp, pattern=args.file_pattern,
                                  drop_edges=args.drop_edge_lines)
    else:
        docs = iter_text_lines(inp)
    if args.limit_docs:
        def _limited(it, n):
            for i, d in enumerate(it):
                if i >= n:
                    break
                yield d
        docs = _limited(docs, args.limit_docs)

    vocab: Counter = Counter()
    n_docs = n_tokens = 0
    t0 = time.time()
    init_args = (args.normalizer, args.min_token_len, args.max_token_len,
                 not args.no_lowercase, args.format == "wiki", args.script)
    capped = False

    with open(out, "w", encoding="utf-8") as fout:
        if args.workers > 1:
            ctx = mp.get_context("fork")
            with ctx.Pool(args.workers, initializer=_init_worker, initargs=init_args) as pool:
                stream = pool.imap(_process_chunk, chunked(docs, args.chunk_docs), chunksize=1)
                for blob, counter, nd, nt in stream:
                    if args.max_tokens and n_tokens >= args.max_tokens:
                        capped = True   # token budget reached (whole chunks, in order)
                        pool.terminate()
                        break
                    if blob:
                        fout.write(blob)
                    vocab.update(counter)
                    n_docs += nd
                    n_tokens += nt
                    if n_docs and (n_docs // args.log_every) != ((n_docs - nd) // args.log_every):
                        el = time.time() - t0
                        print(f"[{el:7.0f}s] docs={n_docs:,} tokens={n_tokens:,} "
                              f"types={len(vocab):,} rate={n_tokens/max(el,1e-9):,.0f} tok/s",
                              flush=True)
        else:
            _init_worker(*init_args)
            for batch in chunked(docs, args.chunk_docs):
                if args.max_tokens and n_tokens >= args.max_tokens:
                    capped = True
                    break
                blob, counter, nd, nt = _process_chunk(batch)
                if blob:
                    fout.write(blob)
                vocab.update(counter)
                n_docs += nd
                n_tokens += nt

    elapsed = time.time() - t0

    # Fail loud on a permanently dead extraction (rule 11): an encoding/parser
    # break that empties every document must not look like a clean small corpus.
    if n_tokens == 0 or n_docs == 0:
        raise SystemExit(f"ABORT: zero usable documents/tokens from {inp} "
                         f"(docs={n_docs}, tokens={n_tokens}) — extraction is broken")

    stats = {
        "input": str(inp.relative_to(REPO_ROOT)) if inp.is_relative_to(REPO_ROOT) else str(inp),
        "output": str(out.relative_to(REPO_ROOT)) if out.is_relative_to(REPO_ROOT) else str(out),
        "lang": args.lang,
        "format": args.format,
        "normalizer": args.normalizer or "identity",
        "script": args.script,
        "max_tokens": args.max_tokens,
        "capped_at_max_tokens": capped,
        "lowercase": not args.no_lowercase,
        "min_token_len": args.min_token_len,
        "max_token_len": args.max_token_len,
        "n_docs": n_docs,
        "n_tokens": n_tokens,
        "n_types": len(vocab),
        "vocab_at_min_count": {str(mc): sum(1 for c in vocab.values() if c >= mc)
                               for mc in MIN_COUNTS},
        "top_20": vocab.most_common(20),
        "input_bytes": inp.stat().st_size,
        "output_bytes": out.stat().st_size,
        "elapsed_sec": round(elapsed, 1),
        "tokens_per_sec": round(n_tokens / max(elapsed, 1e-9)),
        "workers": args.workers,
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "generated_by": "src/preprocess.py",
    }
    if args.sha256:
        stats["input_sha256"] = sha256_file(inp)

    stats_path = out.with_suffix(".stats.json") if out.suffix else Path(str(out) + ".stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)

    if args.vocab_out:
        vpath = Path(args.vocab_out)
        if not vpath.is_absolute():
            vpath = REPO_ROOT / vpath
        with open(vpath, "w", encoding="utf-8") as fh:
            for w, c in vocab.most_common():
                if c >= args.vocab_min_count:
                    fh.write(f"{w}\t{c}\n")

    print(json.dumps({k: v for k, v in stats.items() if k != "top_20"}, indent=2))
    print(f"stats -> {stats_path}")
    return stats


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--format", choices=("wiki", "text", "textdir", "lines"), default="wiki",
                   help="lines: one document per non-empty line, file or dir")
    p.add_argument("--script", choices=tuple(SCRIPT_TOKEN_RE), default="latin",
                   help="token alphabet; devanagari = NFC + letter/mark runs")
    p.add_argument("--drop-edge-lines", action="store_true",
                   help="lines: skip first/last line per file (byte-range slices)")
    p.add_argument("--max-tokens", type=int, default=0,
                   help="stop after this many output tokens (whole chunks, in order)")
    p.add_argument("--file-pattern", default="*.txt",
                   help="textdir: glob for files under --input")
    p.add_argument("--lang", default="en")
    p.add_argument("--workers", type=int, default=max(1, min(30, mp.cpu_count() - 2)))
    p.add_argument("--chunk-docs", type=int, default=200)
    p.add_argument("--min-article-chars", type=int, default=200)
    p.add_argument("--min-token-len", type=int, default=1)
    p.add_argument("--max-token-len", type=int, default=30)
    p.add_argument("--no-lowercase", action="store_true")
    p.add_argument("--normalizer", default=None,
                   help="hook: 'module:function' applied to document text")
    p.add_argument("--limit-docs", type=int, default=0, help="probe mode: stop after N docs")
    p.add_argument("--log-every", type=int, default=100_000, help="progress line every N docs")
    p.add_argument("--vocab-out", default=None, help="write 'token<TAB>count' vocab file")
    p.add_argument("--vocab-min-count", type=int, default=5)
    p.add_argument("--sha256", action="store_true", help="hash the input for the manifest")
    return p


if __name__ == "__main__":
    run(build_parser().parse_args())
