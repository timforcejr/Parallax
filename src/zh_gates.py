"""-- zh gate wrapper for G-H1 OOV, G-H2 stability, G-H3 CSLS P@1.

New file; reuses era_stability/align/preprocess/preprocess_zh/zh_verse_join by import
and edits none of them. Subcommands (each merges its row into outputs/eval/zh_gates.csv
and its section into zh_gates.provenance.json):

    python -u src/zh_gates.py oov
    python -u src/zh_gates.py stability [--stopwords PATH --stopwords-sha256 HEX]
    python -u src/zh_gates.py align

Deliberate difference from hi_stability.py: probes may be single characters
(len(w) >= 1; Hindi used >= 2) because Chinese content words are often one character.
The stopword set and full probe list are written to zh_gates.probes.json next to
zh_gates.csv and hashed in the sidecar. Variant C (wiki.zh.align.vec) is not local, so
it is recorded as "not run". CSLS pool defaults to 100000 as in the Hindi run
(hi_align.provenance.json `--pool 100000`).

G-H1: token OOV < 25% per side on the WEB<->CUV verse join (CUV vs ZHmod, WEB vs ENmod).
G-H2: median top-10 NN-Jaccard over boot pairs >= 0.40 (HI method; zh stopwords).
G-H3: Procrustes ZHmod->ENmod on MUSE zh-en.0-5000, CSLS P@1 on 5000-6500 >= 0.30.
Fails closed (SystemExit) on missing/mismatched inputs. zh tokenisation is
preprocess_zh.normalize (NFKC, OpenCC t2s, jieba) then preprocess.tokenize, i.e. the
exact corpus path.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import MODELS, OUTPUTS_EVAL, REPO_ROOT, ensure_dir  # noqa: E402

ZH_DIR = MODELS / "zh" / "zhmod"
EN_KV = MODELS / "era" / "enmod" / "full.kv"
MUSE_DIR = REPO_ROOT / "data" / "raw" / "muse"
MUSE_TRAIN, MUSE_TEST = "zh-en.0-5000.txt", "zh-en.5000-6500.txt"
CLEAN_STATS = REPO_ROOT / "data" / "clean" / "zhmod.stats.json"
OUT = OUTPUTS_EVAL / "zh_gates.csv"
RUN_DIR = REPO_ROOT / "runs" / "zh_gates"
THRESH = {"G-H1": 0.25, "G-H2": 0.40, "G-H3": 0.30}
MIN_TEST_PAIRS = 1000
DEFAULT_POOL = 100_000   # = Hindi G-H3 run (--pool 100000)
ZH_CORPUS = REPO_ROOT / "data" / "clean" / "zhmod.txt"
PROBE_MIN_LEN = 1        # DELIBERATE difference from hi_stability.py (>= 2): zh words are often 1 char
VARIANT_TAG = "zh gates: ZHmod -> ENmod Procrustes (A-zh); Variant C (wiki.zh.align.vec) not run"
VARIANT_C_NOTE = "not run: wiki.zh.align.vec not local"
FALLBACK_STOP_N = 100
CSV_FIELDS = ["gate", "metric", "value", "threshold", "direction", "met", "n", "note"]


def die(msg: str):
    raise SystemExit(f"ABORT: {msg}")


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


# ------------------------------------------------------------ tokenisation

def zh_tokens(text: str, normalize=None) -> list[str]:
    """Corpus path for zh: preprocess_zh.normalize (NFKC, t2s, jieba) then the
    preprocess tokenizer (letters only, lowercase, len 1..30)."""
    import preprocess as pp
    if normalize is None:
        import preprocess_zh
        normalize = preprocess_zh.normalize
    return pp.tokenize(normalize(text))


def single_token(word: str, normalize=None) -> str | None:
    """The corpus-form token if `word` is exactly one token, else None."""
    t = zh_tokens(word, normalize)
    return t[0] if len(t) == 1 else None


def en_tokens(text: str) -> list[str]:
    import preprocess as pp
    return pp.tokenize(text)


def check_jieba_version(stats_path: Path = CLEAN_STATS) -> str:
    """If-confound: jieba here must equal the one that built the clean corpus."""
    import jieba
    if not stats_path.exists():
        die(f"clean stats {stats_path} missing; cannot confirm jieba version")
    want = json.loads(stats_path.read_text()).get("zh_tools", {}).get("jieba_version")
    if want != jieba.__version__:
        die(f"jieba version mismatch: clean corpus {want!r} vs here {jieba.__version__!r}")
    return jieba.__version__


# ------------------------------------------------------------ MUSE

def verify_muse(muse_dir: Path, names) -> dict:
    """sha256 of each MUSE file must equal data/raw/muse/manifest.json (fail closed)."""
    mf = muse_dir / "manifest.json"
    if not mf.exists():
        die(f"{mf} missing")
    byname = {Path(e["file"]).name: e for e in json.loads(mf.read_text())["files"]}
    out = {}
    for n in names:
        p = muse_dir / n
        if n not in byname:
            die(f"{n} not in MUSE manifest")
        if not p.exists():
            die(f"{p} missing")
        got = sha256_file(p)
        if got != byname[n]["sha256"]:
            die(f"{n} sha256 {got} != manifest {byname[n]['sha256']}")
        out[n] = got
    return out


def load_muse_zh(path: Path, normalize=None):
    """Space-separated '<zh> <en>' lines. Keep zh keys that are exactly one corpus
    token. Returns (pairs [(zh, en_lower)], drop-stats)."""
    if not path.exists():
        die(f"{path} missing")
    pairs, st = [], dict(n_lines=0, dropped_malformed=0, dropped_not_single_token=0,
                         examples_multi=[])
    for line in path.read_text(encoding="utf-8").splitlines():
        t = line.split()
        if len(t) != 2:
            st["dropped_malformed"] += 1
            continue
        st["n_lines"] += 1
        k = single_token(t[0], normalize)
        if k is None:
            st["dropped_not_single_token"] += 1
            if len(st["examples_multi"]) < 10:
                st["examples_multi"].append(t[0])
            continue
        pairs.append((k, t[1].lower()))
    pairs = list(dict.fromkeys(pairs))
    st["n_pairs"] = len(pairs)
    return pairs, st


# ------------------------------------------------------------ stopwords

def load_stopwords(path: Path | None, sha: str | None, normalize=None):
    """stopwords-iso zh (JSON list), pinned by sha256, cut to single-token entries.
    Returns (set, source-info)."""
    if path is None:
        return None, dict(source="fallback", reason="no stopwords-iso zh file given")
    path = Path(path)
    if not path.exists():
        die(f"stopwords file {path} missing")
    got = sha256_file(path)
    if not sha or got != sha:
        die(f"stopwords sha256 {got} != pinned {sha}")
    words = json.loads(path.read_text(encoding="utf-8"))
    kept = {w for w in (single_token(x, normalize) for x in words) if w}
    return kept, dict(source="stopwords-iso zh (MIT)", path=str(path), sha256=got,
                      n_listed=len(words), n_single_token=len(kept))


def fallback_stopwords(kv, n: int = FALLBACK_STOP_N) -> set:
    return set(kv.index_to_key[:n])


# ------------------------------------------------------------ G-H1

def oov_rate(token_lists, vocab) -> tuple[float, int, int]:
    n = o = 0
    for toks in token_lists:
        for t in toks:
            n += 1
            o += t not in vocab
    return (o / n if n else float("nan")), o, n


def verse_oov(join: dict, zh_vocab, en_vocab, zh_tok=zh_tokens, en_tok=en_tokens) -> dict:
    zh_toks = [zh_tok(v["zh"]) for v in join.values()]
    en_toks = [en_tok(v["en"]) for v in join.values()]
    zr, zo, zn = oov_rate(zh_toks, zh_vocab)
    er, eo, en_ = oov_rate(en_toks, en_vocab)
    return dict(zh_oov=zr, zh_oov_tokens=zo, zh_tokens=zn,
                en_oov=er, en_oov_tokens=eo, en_tokens=en_, n_verses=len(join))


# ------------------------------------------------------------ G-H2

def probe_set(ranked: list[str], stop: set, n: int = 200,
              min_len: int = PROBE_MIN_LEN) -> list[str]:
    """Top-`n` ranked non-stopwords. min_len=1 (single characters allowed) is the one
    deliberate difference from hi_stability.py, which used len(w) >= 2."""
    return [w for w in ranked if w not in stop and len(w) >= min_len][:n]


def boot_line_overlap(counts: np.ndarray, seeds: list[int], n_tokens: int,
                      boot_lines: list | None = None) -> dict:
    """Pairwise line overlap of the document bootstraps, replaying
    train_embed.write_bootstrap's draw (same rng/picks) from the line-count index.
    The replay is checked against each boot meta's `boot_lines` (= len(picks)); a
    missing boot_lines is recorded as null with a note, never guessed. If any replay
    disagrees, `pairs` is null (the replay is not the draw that was trained on)."""
    sets, replayed = [], []
    total = int(counts.sum())
    mean = total / len(counts)
    for s in seeds:
        rng = np.random.default_rng(s)
        n_draw = int(n_tokens / mean * 1.10) + 16
        picks = rng.integers(0, len(counts), size=n_draw)
        keep = np.searchsorted(np.cumsum(counts[picks]), n_tokens) + 1
        sets.append(set(picks[:keep].tolist()))
        replayed.append(int(keep))
    boot_lines = boot_lines if boot_lines is not None else [None] * len(seeds)
    check = []
    for sd, rl, bl in zip(seeds, replayed, boot_lines):
        check.append(dict(seed=sd, replayed_lines=rl, meta_boot_lines=bl,
                          match=None if bl is None else bool(int(bl) == rl)))
    notes = []
    if any(c["match"] is None for c in check):
        notes.append("boot_lines absent from some meta: replay not verified (null)")
    if any(c["match"] is False for c in check):
        notes.append("replay boot_lines != meta boot_lines: pairs withheld")
    pairs = {}
    for (a, sa), (b, sb) in combinations(enumerate(sets), 2):
        inter = len(sa & sb)
        pairs[f"{a}-{b}"] = dict(distinct_a=len(sa), distinct_b=len(sb), shared=inter,
                                 jaccard=round(inter / len(sa | sb), 4),
                                 frac_of_a=round(inter / len(sa), 4))
    if any(c["match"] is False for c in check):
        pairs = None
    return dict(pairs=pairs, replay_check=check, note="; ".join(notes) or None)


def stability(kvs, probes, cand, topk=10):
    from era_stability import topk_sets
    per = [topk_sets(kv, probes, cand, topk) for kv in kvs]
    means = []
    for w in probes:
        js = [len(per[a][w] & per[b][w]) / len(per[a][w] | per[b][w])
              for a, b in combinations(range(len(per)), 2)]
        means.append(np.mean(js))
    means = np.asarray(means)
    if not np.isfinite(means).all():
        die("non-finite Jaccard")
    return means


# ------------------------------------------------------------ G-H3

def csls_p1(src_kv, tgt_kv, train_pairs, test_pairs, pool: int = DEFAULT_POOL):
    from align import bli_hits, fit_pair, gold_map
    # After OpenCC t2s, traditional chars can collapse onto a simplified test key
    # (e.g. 卷, 雕). Drop every train pair whose key is also a test key.
    test_keys = {a for a, _ in test_pairs}
    leaked = sorted({a for a, _ in train_pairs if a in test_keys})
    n_train_in = len(train_pairs)
    train_pairs = [(a, b) for a, b in train_pairs if a not in test_keys]
    n_dropped_train = n_train_in - len(train_pairs)
    in_s, in_t = src_kv.key_to_index, tgt_kv.key_to_index
    tr = [(a, b) for a, b in train_pairs if a in in_s and b in in_t]
    te = [(a, b) for a, b in test_pairs if a in in_s and b in in_t]
    if len(te) < MIN_TEST_PAIRS:
        die(f"If-null: only {len(te)} usable test pairs (<{MIN_TEST_PAIRS}); stop, Planner rules")
    W, n = fit_pair(src_kv, tgt_kv, tr)
    gold = gold_map(te)
    test_w = list(dict.fromkeys(a for a, _ in te))
    hit_nn, hit_cs, pool_len = bli_hits(src_kv, tgt_kv, W, test_w, gold, pool)
    return dict(p1_csls=float(hit_cs.mean()), p1_nn=float(hit_nn.mean()), n_train_pairs=n,
                n_usable_test_pairs=len(te), n_test_words=len(test_w), pool=pool_len,
                pool_requested=pool, n_train_usable_of=len(train_pairs), n_test_of=len(test_pairs),
                train_test_key_overlap=dict(n_keys=len(leaked), keys=leaked,
                                            n_train_pairs_dropped=n_dropped_train))


# ------------------------------------------------------------ outputs

def merge_csv(path: Path, row: dict) -> None:
    rows = []
    if path.exists():
        rows = [r for r in csv.DictReader(path.open()) if r["gate"] != row["gate"]]
    rows.append({k: row.get(k, "") for k in CSV_FIELDS})
    rows.sort(key=lambda r: r["gate"])
    ensure_dir(path.parent)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        w.writeheader()
        w.writerows(rows)


def emb_records(paths) -> list[dict]:
    """rule-5 embeddings entries: {path, mtime, sha256}."""
    out = []
    for q in paths:
        q = Path(q)
        out.append(dict(path=str(q), mtime=q.stat().st_mtime, sha256=sha256_file(q)))
    return out


def _rel(q) -> str:
    try:
        return str(Path(q).resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(q)


def write_outputs(out: Path, run_dir: Path, gate: str, row: dict, section: dict) -> None:
    """Merge the CSV row and a rule-5-shaped sidecar (top-level embeddings/corpus_roots/
    seed_dictionary/git/argv/gensim_version/variant_tag, like hi_align.provenance.json),
    with per-gate detail under `gates`."""
    merge_csv(out, row)
    side_p = out.with_suffix(".provenance.json")
    side = json.loads(side_p.read_text()) if side_p.exists() else {"gates": {}}
    git = lambda *a: subprocess.run(["git", *a], cwd=REPO_ROOT, capture_output=True,
                                    text=True).stdout.strip()
    try:
        import gensim
        gv = gensim.__version__
    except ImportError:
        gv = None
    ts = datetime.now(timezone.utc).isoformat()
    emb = emb_records(section.get("embeddings", []))
    section = dict(section, embeddings=emb, timestamp=ts, argv=sys.argv,
                   interpreter=sys.executable, git_hash=git("rev-parse", "HEAD"),
                   git_dirty=bool(git("status", "--porcelain")),
                   eval_script="src/zh_gates.py", seed_dictionary=section.get("seed_dictionary"))
    side.setdefault("gates", {})[gate] = section
    by_path = {e["path"]: e for e in side.get("embeddings", [])}
    by_path.update({e["path"]: e for e in emb})
    side["embeddings"] = list(by_path.values())
    roots = list(dict.fromkeys(side.get("corpus_roots", []) + section.get("corpus_roots", [])))
    side["corpus_roots"] = roots
    sd = list(dict.fromkeys((side.get("seed_dictionary") or []) + (section.get("seed_dictionary") or [])))
    side["seed_dictionary"] = sd
    side.update(git_hash=section["git_hash"], git_dirty=section["git_dirty"],
                eval_script="src/zh_gates.py", argv=sys.argv, interpreter=sys.executable,
                gensim_version=gv, faiss_version=None, timestamp=ts, variant_tag=VARIANT_TAG,
                variant_c=VARIANT_C_NOTE)
    side["extra"] = dict(variant_tag=VARIANT_TAG,
                         gate="G-H1 OOV<25%; G-H2 median NN-Jaccard>=0.40; G-H3 CSLS P@1>=0.30",
                         probe_min_len_note="single-character probes allowed (len>=1); hi_stability.py used >=2")
    side["sha256_csv"] = sha256_file(out)
    side_p.write_text(json.dumps(side, indent=2, ensure_ascii=False, default=str))
    ensure_dir(run_dir)
    (run_dir / f"manifest_{gate}.json").write_text(json.dumps(
        dict(gate=gate, csv=str(out), csv_sha256=side["sha256_csv"], row=row,
             section=section), indent=2, ensure_ascii=False, default=str))
    print(f"[{gate}] {row['metric']}={row['value']} thr {row['direction']}{row['threshold']} "
          f"met={row['met']}", flush=True)


def _gate_row(gate, metric, value, direction, n, note=""):
    thr = THRESH[gate]
    met = value < thr if direction == "<" else value >= thr
    return dict(gate=gate, metric=metric, value=round(float(value), 4), threshold=thr,
                direction=direction, met=bool(met), n=n, note=note)


def _need(p: Path) -> Path:
    if not p.exists():
        die(f"required input {p} missing")
    return p


def _meta(p: Path) -> dict:
    return json.loads(_need(p).read_text())


# ------------------------------------------------------------ commands

def cmd_oov(a) -> None:
    from zh_verse_join import load_join, JoinError
    jv = check_jieba_version(Path(a.clean_stats))
    try:
        join = load_join(Path(a.join_dir))
    except (JoinError, OSError, KeyError) as e:
        die(f"verse join: {e!r}")
    from align import load_kv
    zkv, ekv = load_kv(_need(Path(a.zh_kv))), load_kv(_need(Path(a.en_kv)))
    r = verse_oov(join, set(zkv.key_to_index), set(ekv.key_to_index))
    worst = max(r["zh_oov"], r["en_oov"])
    row = _gate_row("G-H1", "max_side_token_oov", worst, "<", r["n_verses"],
                    f"zh(CUV vs ZHmod)={r['zh_oov']:.4f} en(WEB vs ENmod)={r['en_oov']:.4f}")
    jdir = Path(a.join_dir)
    write_outputs(Path(a.out), Path(a.run_dir), "G-H1", row, dict(
        result=r, jieba_version=jv, embeddings=[str(a.zh_kv), str(a.en_kv)],
        corpus_roots=[_rel(ZH_CORPUS), _rel(jdir)],
        input_hashes={"verse_join.json": sha256_file(jdir / "verse_join.json"),
                      "verse_join_manifest.json": sha256_file(jdir / "verse_join_manifest.json"),
                      str(a.zh_kv): sha256_file(Path(a.zh_kv)), str(a.en_kv): sha256_file(Path(a.en_kv))}))


def cmd_stability(a) -> None:
    from align import load_kv
    jv = check_jieba_version(Path(a.clean_stats))
    d = Path(a.zh_dir)
    boots = sorted(d.glob("boot*.kv"))
    if len(boots) < 2:
        die(f"{len(boots)} bootstrap models under {d} (<2)")
    metas = [_meta(p.with_suffix(".meta.json")) for p in boots]
    toks = {m.get("bootstrap_tokens") for m in metas}
    if len(toks) != 1 or None in toks:
        die(f"bootstrap_tokens inconsistent/missing across boots: {toks}")
    kvs = [load_kv(p) for p in boots]
    shared = set(kvs[0].key_to_index)
    for kv in kvs[1:]:
        shared &= set(kv.key_to_index)
    ranked = [w for w in kvs[0].index_to_key if w in shared]
    stop, stop_info = load_stopwords(Path(a.stopwords) if a.stopwords else None,
                                     a.stopwords_sha256)
    if stop is None:
        stop = fallback_stopwords(kvs[0])
        stop_info.update(n_stop=len(stop), rule=f"top {FALLBACK_STOP_N} most frequent ZHmod boot00 types")
    probes = probe_set(ranked, stop, a.probes)
    if len(probes) < 20:
        die(f"only {len(probes)} probes")
    cand = list(dict.fromkeys(ranked[:a.max_candidates] + probes))
    means = stability(kvs, probes, cand, a.topk)
    med = float(np.median(means))

    overlap = None
    seeds = [m.get("seed") for m in metas]
    corpus = Path(metas[0].get("corpus", ""))
    idx = corpus.with_suffix(corpus.suffix + ".lineidx.npz")
    if None not in seeds and idx.exists():
        # boot_lines may be absent from a meta -> null (recorded, not guessed)
        overlap = boot_line_overlap(np.load(idx)["counts"], seeds, int(metas[0]["bootstrap_tokens"]),
                                    [m.get("boot_lines") for m in metas])
    probe_p = Path(a.out).with_name("zh_gates.probes.json")
    ensure_dir(probe_p.parent)
    probe_p.write_text(json.dumps(dict(
        rule=f"probes = first {a.probes} ranked shared types not in stopwords, len(w) >= {PROBE_MIN_LEN} "
             "(DELIBERATE difference from hi_stability.py, which used len(w) >= 2: zh content words are often one char)",
        stopwords_info=stop_info, stopwords=sorted(stop), n_probes=len(probes), probes=probes),
        indent=2, ensure_ascii=False))
    note = f"coarse n={len(boots)}; boot_tokens={metas[0]['bootstrap_tokens']}; stopwords={stop_info['source']}"
    row = _gate_row("G-H2", "median_top10_nn_jaccard", med, ">=", len(probes), note)
    write_outputs(Path(a.out), Path(a.run_dir), "G-H2", row, dict(
        median=med, mean=float(means.mean()), p25=float(np.percentile(means, 25)),
        p75=float(np.percentile(means, 75)), n_probes=len(probes), topk=a.topk,
        n_candidates=len(cand), shared_vocab=len(shared),
        boot_tokens=metas[0]["bootstrap_tokens"], boot_line_overlap=overlap,
        boot_line_overlap_note=("lineidx cache or seeds unavailable" if overlap is None
                                else overlap["note"]),
        probe_min_len=PROBE_MIN_LEN,
        probe_min_len_note="single-char probes allowed; hi_stability.py used len>=2 (deliberate)",
        probes_file=str(probe_p), probes_file_sha256=sha256_file(probe_p),
        corpus_roots=[_rel(corpus)] if str(corpus) else [],
        stopwords=stop_info, probes_head=probes[:30], jieba_version=jv,
        embeddings=[str(p) for p in boots], model_metas=metas,
        input_hashes={str(p): sha256_file(p) for p in boots}))


def cmd_align(a) -> None:
    from align import load_kv
    jv = check_jieba_version(Path(a.clean_stats))
    hashes = verify_muse(Path(a.muse_dir), [MUSE_TRAIN, MUSE_TEST])
    tr, st_tr = load_muse_zh(Path(a.muse_dir) / MUSE_TRAIN)
    te, st_te = load_muse_zh(Path(a.muse_dir) / MUSE_TEST)
    skv, tkv = load_kv(_need(Path(a.zh_kv))), load_kv(_need(Path(a.en_kv)))
    r = csls_p1(skv, tkv, tr, te, a.pool)
    row = _gate_row("G-H3", "zh_to_enmod_csls_p1", r["p1_csls"], ">=", r["n_test_words"],
                    f"NN P@1={r['p1_nn']:.4f}; train {r['n_train_pairs']}; pool {r['pool']} "
                    f"(requested {r['pool_requested']}); dropped {r['train_test_key_overlap']['n_train_pairs_dropped']} "
                    f"train pairs sharing a test key; Variant C {VARIANT_C_NOTE}")
    from align import CSLS_VERSION
    merge_csv(Path(a.out), dict(gate="Variant-C", metric="wiki.zh.align.vec CSLS P@1",
                                value="", threshold="", direction="", met="", n="",
                                note=VARIANT_C_NOTE))
    mf_sha = sha256_file(Path(a.muse_dir) / "manifest.json")
    write_outputs(Path(a.out), Path(a.run_dir), "G-H3", row, dict(
        result=r, muse_drops=dict(train=st_tr, test=st_te), csls_version=CSLS_VERSION,
        variant_c=dict(status="not run", reason=VARIANT_C_NOTE),
        corpus_roots=[_rel(ZH_CORPUS)],
        jieba_version=jv, seed_dictionary=[str(Path(a.muse_dir) / n) for n in hashes],
        muse_file_sha256=hashes, muse_manifest_sha256=mf_sha,
        embeddings=[str(a.zh_kv), str(a.en_kv)],
        input_hashes={str(a.zh_kv): sha256_file(Path(a.zh_kv)), str(a.en_kv): sha256_file(Path(a.en_kv))},
        model_metas={"zh": _meta(Path(a.zh_kv).with_suffix(".meta.json"))}))


def build_parser():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, fn in (("oov", cmd_oov), ("stability", cmd_stability), ("align", cmd_align)):
        s = sub.add_parser(name)
        s.set_defaults(fn=fn)
        s.add_argument("--out", default=str(OUT))
        s.add_argument("--run-dir", default=str(RUN_DIR))
        s.add_argument("--clean-stats", default=str(CLEAN_STATS))
        s.add_argument("--zh-kv", default=str(ZH_DIR / "full.kv"))
        s.add_argument("--en-kv", default=str(EN_KV))
        if name == "oov":
            s.add_argument("--join-dir", default=str(REPO_ROOT / "data/bible/zh_bible_v1"))
        if name == "stability":
            s.add_argument("--zh-dir", default=str(ZH_DIR))
            s.add_argument("--stopwords", default=None)
            s.add_argument("--stopwords-sha256", default=None)
            s.add_argument("--probes", type=int, default=200)
            s.add_argument("--topk", type=int, default=10)
            s.add_argument("--max-candidates", type=int, default=100_000)
        if name == "align":
            s.add_argument("--muse-dir", default=str(MUSE_DIR))
            s.add_argument("--pool", type=int, default=DEFAULT_POOL)
    return p


def main() -> None:
    a = build_parser().parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
