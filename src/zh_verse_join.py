"""zh verse join, WEB (eng-web) <-> CUV (cmn-cu89s), fail-closed.

Reads the two eBible VPL verse files, checks their sha256 against
data/bible/zh_bible_v1/source_manifest.json, recomputes the manifest's verse
counts, joins on verse ID, drops the CUV verses that hold merged English verses,
and writes verse_join.json (local, gitignored: CUV text, private course use,
#14) plus verse_join_manifest.json (hashes and counts only, no verse text).

Usage: python src/zh_verse_join.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paths import REPO_ROOT  # noqa: E402

ZH_DIR = REPO_ROOT / "data/bible/zh_bible_v1"
SOURCE_MANIFEST = ZH_DIR / "source_manifest.json"
JOIN_PATH = ZH_DIR / "verse_join.json"
JOIN_MANIFEST = ZH_DIR / "verse_join_manifest.json"
SCHEMA = "zh_verse_join.1"
LINE = re.compile(r"^([0-9A-Z]{3} \d+:\d+) (.*)$")


class JoinError(RuntimeError):
    """Raised on any input or output mismatch; the join never degrades silently."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def parse_vpl(path: Path) -> dict[str, str]:
    """Parse '<BOOK> <ch>:<v> <text>' lines (NFC, stripped). Duplicate/odd lines are fatal."""
    out: dict[str, str] = {}
    with open(path, encoding="utf-8") as f:
        for n, raw in enumerate(f, 1):
            line = unicodedata.normalize("NFC", raw.rstrip("\n").rstrip("\r"))
            if not line.strip():
                continue
            m = LINE.match(line)
            if not m:
                raise JoinError(f"{path.name}:{n}: unparsable line")
            key, text = m.group(1), m.group(2).strip()
            if key in out:
                raise JoinError(f"{path.name}:{n}: duplicate verse id {key}")
            out[key] = text
    return out


def sort_key(k: str) -> tuple[str, int, int]:
    b, cv = k.split(" ")
    c, v = cv.split(":")
    return b, int(c), int(v)


def _verify_files(entry: dict, root: Path) -> dict:
    """Every manifest-listed file of this edition must hash as pinned."""
    rec = {}
    for f in entry["files"]:
        p = root / f["path"]
        if not p.is_file():
            raise JoinError(f"missing source file {f['path']}")
        got = sha256_file(p)
        if got != f["sha256"]:
            raise JoinError(f"sha256 mismatch for {f['path']}: {got} != {f['sha256']}")
        rec[f["path"]] = got
    arch = entry["archive"]
    ap = root / arch["path"]
    if not ap.is_file() or sha256_file(ap) != arch["sha256"]:
        raise JoinError(f"archive {arch['path']} missing or sha256 mismatch")
    rec[arch["path"]] = arch["sha256"]
    return rec


def build_join(root: Path = REPO_ROOT, source_manifest: Path = SOURCE_MANIFEST) -> tuple[dict, dict]:
    sm = json.loads(Path(source_manifest).read_text(encoding="utf-8"))
    if sm.get("schema") != "zh_bible_v1.source.1":
        raise JoinError(f"unexpected source manifest schema {sm.get('schema')}")
    hashes = {**_verify_files(sm["chinese"], root), **_verify_files(sm["english"], root)}
    zh = parse_vpl(root / sm["chinese"]["verse_file"])
    en = parse_vpl(root / sm["english"]["verse_file"])
    vc = sm["verse_counts"]
    zh_books = {k.split(" ")[0] for k in zh}
    en_keys = sorted(en, key=sort_key)
    zh_empty = sum(1 for t in zh.values() if not t)
    en_empty = sum(1 for t in en.values() if not t)
    common = [k for k in en_keys if k in zh and zh[k] and en[k]]
    checks = {"zh_keys": len(zh), "zh_empty": zh_empty, "zh_books": len(zh_books),
              "en_keys": len(en), "en_empty": en_empty, "common_nonempty": len(common),
              "zh_only_keys": len([k for k in zh if k not in en])}
    for name, got in checks.items():
        if got != vc[name]:
            raise JoinError(f"count {name}: recomputed {got} != manifest {vc[name]}")
    # CUV merges some verses: an English protestant key with no Chinese key has its text
    # inside the nearest preceding English key that does have a Chinese key.
    merged_zh: set[str] = set()
    missing_en = [k for k in en_keys if k.split(" ")[0] in zh_books and k not in zh]
    if len(missing_en) != 86:
        raise JoinError(f"protestant English keys without Chinese key: {len(missing_en)} != 86")
    pos = {k: i for i, k in enumerate(en_keys)}
    for k in missing_en:
        i = pos[k] - 1
        while i >= 0 and en_keys[i] not in zh:
            i -= 1
        if i < 0 or en_keys[i].split(" ")[0] != k.split(" ")[0]:
            raise JoinError(f"merged verse {k} has no preceding Chinese verse in its book")
        merged_zh.add(en_keys[i])
    if len(merged_zh) != 83:
        raise JoinError(f"merged Chinese verses {len(merged_zh)} != 83")
    keep = [k for k in common if k not in merged_zh]
    if len(keep) != vc["common_nonempty_excluding_merged"]:
        raise JoinError(f"join size {len(keep)} != manifest {vc['common_nonempty_excluding_merged']}")
    join = {k: {"en": en[k], "zh": zh[k]} for k in keep}
    for k, v in join.items():  # fail closed: IDs and texts line up with the sources
        if zh[k] != v["zh"] or en[k] != v["en"]:
            raise JoinError(f"join text mismatch at {k}")
    manifest = {"schema": SCHEMA, "source_manifest": str(Path(source_manifest).relative_to(root)),
                "source_manifest_sha256": sha256_file(Path(source_manifest)),
                "source_sha256": hashes, "recomputed_counts": checks,
                "merged_zh_dropped": len(merged_zh), "joined": len(keep),
                "books": len({k.split(" ")[0] for k in keep}),
                "chapters": len({k.rsplit(":", 1)[0] for k in keep}),
                "note": "no verse text in this manifest; verse_join.json is local and gitignored (CUV, #14)"}
    return join, manifest


def write_join(out_dir: Path = ZH_DIR, root: Path = REPO_ROOT) -> dict:
    join, manifest = build_join(root, root / "data/bible/zh_bible_v1/source_manifest.json")
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / "verse_join.json"
    jp.write_text(json.dumps(join, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    manifest["verse_join_sha256"] = sha256_file(jp)
    (out_dir / "verse_join_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def load_join(dir_: Path = ZH_DIR) -> dict:
    """Load verse_join.json after checking its sha256 against the manifest (fail closed)."""
    mf = json.loads((dir_ / "verse_join_manifest.json").read_text(encoding="utf-8"))
    jp = dir_ / "verse_join.json"
    if sha256_file(jp) != mf["verse_join_sha256"]:
        raise JoinError("verse_join.json does not match verse_join_manifest.json sha256")
    join = json.loads(jp.read_text(encoding="utf-8"))
    if len(join) != mf["joined"]:
        raise JoinError("verse_join.json row count differs from manifest")
    return join


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, default=ZH_DIR)
    a = ap.parse_args()
    m = write_join(a.out_dir)
    print(json.dumps({k: m[k] for k in ("joined", "books", "chapters", "merged_zh_dropped", "verse_join_sha256")}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
