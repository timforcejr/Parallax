"""acquire the EN era cells (EN1600 VEP2 SimpleText, EN1885 SPGC).

EN1600 = uwgraphics/VEP2_TCP_SimpleText (EEBO-TCP Phase I+II SimpleText, ORIGINAL
spelling) sliced to TCP derived date 1580-1640, A*/B* (EEBO) prefixes only.
EN1885 = SPGC (Zenodo 2422561) English books, author year-of-birth 1825-1875
.  Both write data/raw/era/<cell>/ + manifest.json; bulk
stays gitignored, only the manifest is tracked.

Usage: python src/acquire_era_en.py {en1600,en1885,manifest_md} [...]
Resume-capable: partial archives are continued with HTTP Range where the server
allows it (Zenodo does; codeload does not -> restart), extraction skips files
already present with the expected size.
"""
import csv, hashlib, io, json, os, re, shutil, sys, time, zipfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "era"
ARCH = RAW / "_archives"
UA = {"User-Agent": f"DukeNLPClassProject/0.1 ({os.environ.get('CONTACT_EMAIL', 'contact unavailable')}) era-acquisition"}

VEPMETA = "https://raw.githubusercontent.com/uwgraphics/VEP-corpora/master/"
VEP2ZIP = "https://codeload.github.com/uwgraphics/VEP2_TCP_SimpleText/zip/refs/heads/main"
VEP2REPO = "https://github.com/uwgraphics/VEP2_TCP_SimpleText"
SPGC = "https://zenodo.org/api/records/2422561/files/%s/content"
SPGC_META = "SPGC-metadata-2018-07-18.csv"
SPGC_TOK = "SPGC-tokens-2018-07-18.zip"


def log(*a):
    print(f"[{datetime.now():%H:%M:%S}]", *a, flush=True)


def get(url, **kw):
    """GET with backoff on 429/5xx (Zenodo rate-limits hard)."""
    for k in range(8):
        try:
            r = requests.get(url, headers={**UA, **kw.pop("headers", {})}, timeout=300, **kw)
        except requests.RequestException as e:
            log(f"  retry {k}: {e}")
            time.sleep(15 * (k + 1))
            continue
        if r.status_code in (200, 206):
            return r
        log(f"  HTTP {r.status_code} on {url[:80]} -> backoff")
        time.sleep(20 * (k + 1))
    raise RuntimeError(f"FATAL: giving up on {url}")


def sha256_file(p, also_md5=False):
    h, m = hashlib.sha256(), hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
            if also_md5:
                m.update(b)
    return (h.hexdigest(), m.hexdigest()) if also_md5 else h.hexdigest()


def download(url, dest, resume=True, expect_bytes=None):
    """Streamed download; resumes a .part file via Range when the server allows it."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    if dest.exists() and (expect_bytes is None or dest.stat().st_size == expect_bytes):
        log(f"  have {dest.name} ({dest.stat().st_size/1e9:.2f} GB) - skip download")
        return dest
    for attempt in range(10):
        have = part.stat().st_size if (resume and part.exists()) else 0
        if have and not resume:
            part.unlink(); have = 0
        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
        try:
            r = requests.get(url, headers=headers, stream=True, timeout=300)
            if have and r.status_code != 206:      # server ignored Range -> start over
                log(f"  no resume support (HTTP {r.status_code}); restarting")
                r.close(); part.unlink(); have = 0
                r = requests.get(url, headers=dict(UA), stream=True, timeout=300)
            if r.status_code not in (200, 206):
                log(f"  HTTP {r.status_code}; backoff"); r.close()
                time.sleep(30 * (attempt + 1)); continue
            total = have + int(r.headers.get("content-length", 0) or 0)
            t0, last = time.time(), have
            with open(part, "ab" if have else "wb") as f:
                for chunk in r.iter_content(1 << 22):
                    f.write(chunk)
                    if f.tell() - last > 5e8:
                        last = f.tell()
                        log(f"  {last/1e9:.2f}/{total/1e9:.2f} GB "
                            f"({(last-have)/1e6/max(time.time()-t0,1):.1f} MB/s)")
            n = part.stat().st_size
            if expect_bytes and n != expect_bytes:
                log(f"  short read {n} != {expect_bytes}; resuming"); time.sleep(20); continue
            if total and n < total:
                log(f"  short read {n} < {total}; resuming"); time.sleep(20); continue
            part.rename(dest)
            log(f"  downloaded {dest.name} ({n/1e9:.2f} GB)")
            return dest
        except requests.RequestException as e:
            log(f"  transfer error: {e}; retry"); time.sleep(30 * (attempt + 1))
    raise RuntimeError(f"FATAL: download failed {url}")


def write_manifest(cell, d):
    out = RAW / cell / "manifest.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    d["generated_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    d["generated_by"] = "src/acquire_era_en.py"
    out.write_text(json.dumps(d, indent=2) + "\n")
    log(f"wrote {out}")
    return out


# ---------------------------------------------------------------- EN1600
def en1600(lo=1580, hi=1640):
    RAW.mkdir(parents=True, exist_ok=True)
    meta = ARCH / "vep_meta"
    meta.mkdir(parents=True, exist_ok=True)
    for f in ("tcp_dense_integer_publication_dates.csv", "tcp_ascii_standardized.csv"):
        p = meta / f
        if not p.exists():
            p.write_bytes(get(VEPMETA + f).content)
    dates = pd.read_csv(meta / "tcp_dense_integer_publication_dates.csv").set_index("TCP")
    info = pd.read_csv(meta / "tcp_ascii_standardized.csv").set_index("TCP")
    df = dates.join(info[["Status"]], how="left")
    eebo = df[df.index.astype(str).str[0].isin(["A", "B"])]
    sl = eebo[(eebo["Derived Date"] >= lo) & (eebo["Derived Date"] <= hi)]
    want = set(sl.index.astype(str))
    log(f"EN1600 slice {lo}-{hi}: {len(want)} EEBO-TCP ids from VEP metadata")

    zp = download(VEP2ZIP, ARCH / "VEP2_TCP_SimpleText-main.zip", resume=False)
    log("hashing archive...")
    sha, md5 = sha256_file(zp, also_md5=True)
    log(f"  sha256={sha}")

    outdir = RAW / "en1600" / "texts"
    outdir.mkdir(parents=True, exist_ok=True)
    tokens = files = chars = 0
    missing = []
    seen = set()
    with zipfile.ZipFile(zp) as z:
        byid = {}
        for i in z.infolist():
            if i.filename.endswith(".txt"):
                byid[Path(i.filename).stem] = i
        for tid in sorted(want):
            i = byid.get(tid)
            if i is None:
                missing.append(tid); continue
            dst = outdir / f"{tid}.txt"
            if not (dst.exists() and dst.stat().st_size == i.file_size):
                with z.open(i) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            b = dst.read_bytes()
            tokens += len(b.split())
            chars += len(b)
            files += 1
            seen.add(tid)
            if files % 2000 == 0:
                log(f"  extracted {files}/{len(want)}, {tokens/1e6:.1f}M tokens")
    log(f"EN1600: {files} files, {tokens} tokens, {chars/1e9:.2f} GB, {len(missing)} ids missing from repo")
    write_manifest("en1600", dict(
        cell="EN1600", description="EEBO-TCP Phase I+II VEP2 SimpleText, ORIGINAL spelling, "
        f"TCP derived date {lo}-{hi}, EEBO (A*/B*) prefixes only",
        source_repo=VEP2REPO, source_archive_url=VEP2ZIP,
        metadata_source=VEPMETA + "tcp_dense_integer_publication_dates.csv",
        filter_rule=f"VEP 'Derived Date' in [{lo},{hi}] AND TCP id starts with A or B",
        archive_bytes=zp.stat().st_size, archive_sha256=sha, archive_md5=md5,
        file_count=files, ids_in_slice=len(want), ids_missing_from_repo=len(missing),
        missing_ids_sample=missing[:20],
        tokens=tokens, tokenizer="whitespace split on SimpleText ASCII",
        bytes_on_disk=chars, text_dir="data/raw/era/en1600/texts",
        licence="TCP transcriptions: public domain (Phase I 2015, Phase II 2020-08). "
        "VEP2 SimpleText derivatives: CC BY-NC-SA 4.0 (VEP corpora); VEP metadata CC BY 4.0",
        licence_url="https://textcreationpartnership.org/faq/#faq05",
        d8_estimate_tokens=348452886))
    return tokens


# ---------------------------------------------------------------- EN1885
def en1885(bmin=1825, bmax=1875):
    RAW.mkdir(parents=True, exist_ok=True)
    mp = ARCH / SPGC_META
    if not mp.exists():
        mp.parent.mkdir(parents=True, exist_ok=True)
        mp.write_bytes(get(SPGC % SPGC_META).content)
    meta = pd.read_csv(mp)
    lang = meta.language.astype(str)
    en = meta[lang.str.contains("'en'") & (lang.str.count(",") == 0) & (meta.type == "Text")]
    b = en.authoryearofbirth
    sel = en[(b >= bmin) & (b <= bmax)]
    want = set(sel.id.astype(str))
    log(f"EN1885: {len(want)} English books, author birth {bmin}-{bmax}")

    zp = download(SPGC % SPGC_TOK, ARCH / SPGC_TOK, resume=True, expect_bytes=6378753708)
    log("hashing archive...")
    sha, md5 = sha256_file(zp, also_md5=True)
    log(f"  sha256={sha} md5={md5}")

    outdir = RAW / "en1885" / "tokens"
    outdir.mkdir(parents=True, exist_ok=True)
    tokens = files = nbytes = 0
    missing = []
    with zipfile.ZipFile(zp) as z:
        byid = {Path(i.filename).stem.replace("_tokens", ""): i
                for i in z.infolist() if i.filename.endswith("_tokens.txt")}
        for pid in sorted(want):
            i = byid.get(pid)
            if i is None:
                missing.append(pid); continue
            dst = outdir / f"{pid}_tokens.txt"
            if not (dst.exists() and dst.stat().st_size == i.file_size):
                with z.open(i) as src, open(dst, "wb") as f:
                    shutil.copyfileobj(src, f, 1 << 20)
            data = dst.read_bytes()
            n = data.count(b"\n") + (0 if data.endswith(b"\n") or not data else 1)
            tokens += n
            nbytes += len(data)
            files += 1
            if files % 2000 == 0:
                log(f"  extracted {files}/{len(want)}, {tokens/1e6:.1f}M tokens")
    log(f"EN1885: {files} books, {tokens} tokens, {nbytes/1e9:.2f} GB, {len(missing)} ids absent from tokens zip")
    write_manifest("en1885", dict(
        cell="EN1885", description="Standardized Project Gutenberg Corpus (SPGC 2018-07-18) "
        "English books, one token per line, filtered by AUTHOR year of birth",
        source_record="https://zenodo.org/records/2422561",
        source_archive_url=SPGC % SPGC_TOK, metadata_url=SPGC % SPGC_META,
        filter_rule=f"language=='['en']' (single language) AND type=='Text' AND "
        f"authoryearofbirth in [{bmin},{bmax}]  -- NOTE: author birth date, NOT "
        "publication date",
        confound_note="SPGC metadata carries no publication date; the era cell is defined by "
        "author birth cohort 1825-1875, i.e. writers active c.1850-1900. Individual books may "
        "have been published outside 1850-1900. 100-book sample for Review: sample_for_review.csv",
        archive_bytes=zp.stat().st_size, archive_sha256=sha, archive_md5=md5,
        file_count=files, ids_in_filter=len(want), ids_missing_from_zip=len(missing),
        missing_ids_sample=missing[:20],
        tokens=tokens, tokenizer="SPGC tokenizer (one token per line; count = lines)",
        bytes_on_disk=nbytes, text_dir="data/raw/era/en1885/tokens",
        licence="Zenodo record CC BY 4.0; underlying texts Project Gutenberg (public domain in the US)",
        licence_url="https://creativecommons.org/licenses/by/4.0/",
        d8_estimate_tokens=1261763378))
    # 100-book sample for Review
    got = sorted(want - set(missing))
    samp = sel[sel.id.isin(got)].sample(min(100, len(got)), random_state=7)
    cols = [c for c in ("id", "title", "author", "authoryearofbirth", "authoryearofdeath",
                        "language", "subjects") if c in samp.columns]
    samp[cols].to_csv(RAW / "en1885" / "sample_for_review.csv", index=False)
    log(f"wrote {RAW/'en1885'/'sample_for_review.csv'} ({len(samp)} books)")
    return tokens


# ---------------------------------------------------------------- MANIFEST.md
def manifest_md():
    rows = []
    for cell in ("en1600", "en1885"):
        p = RAW / cell / "manifest.json"
        if p.exists():
            rows.append(json.loads(p.read_text()))
    out = ROOT / "data" / "MANIFEST.md"
    lines = ["# Data source manifest",
             "",
             "Tracked record of every acquired corpus: URL, bytes, tokens, licence, SHA256.",
             "The bulk itself lives under `data/raw/**` and is gitignored (rule: nothing large",
             "in the project records). Per-cell detail: `data/raw/era/<cell>/manifest.json`.",
             "",
             "## Era track",
             "",
             "| Cell | Source URL | Archive bytes | Files | Tokens | Licence | Archive SHA256 |",
             "|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append("| {} | {} | {:,} | {:,} | {:,} | {} | `{}` |".format(
            r["cell"], r["source_archive_url"], r["archive_bytes"], r["file_count"],
            r["tokens"], r["licence"].split(";")[0], r["archive_sha256"]))
    lines += ["",
              "ENmod / ESmod (enwiki, eswiki dumps) are acquired under directive and add",
              "their own rows there. ES1600 is on hold.", ""]
    out.write_text("\n".join(lines))
    log(f"wrote {out}")


if __name__ == "__main__":
    cmds = sys.argv[1:] or ["en1600", "en1885", "manifest_md"]
    for c in cmds:
        log(f"=== {c} ===")
        {"en1600": en1600, "en1885": en1885, "manifest_md": manifest_md}[c]()
    log("DONE")
