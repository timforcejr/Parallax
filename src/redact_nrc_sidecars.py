"""Redact per-word NRC VAD values from provenance sidecars (S-6; docs/licence_flags.md).

Drops every `nrc_es`/`nrc_en` key anywhere in the sidecar, keeps sha256_csv and all scalars.
Usage: redact_nrc_sidecars.py BACKUP_DIR SIDECAR [SIDECAR ...]   (backs up byte-for-byte first;
refuses to overwrite an existing backup). Idempotent on already-redacted files.
"""
import hashlib, json, shutil, sys
from pathlib import Path

DROP = {"nrc_es", "nrc_en"}


def _strip(x):
    if isinstance(x, dict):
        return {k: _strip(v) for k, v in x.items() if k not in DROP}
    if isinstance(x, list):
        return [_strip(v) for v in x]
    return x


def redact(obj):
    out = _strip(obj)
    out.setdefault("summary", {})["nrc_redacted"] = "per-word nrc_es/nrc_en dropped (docs/licence_flags.md)"
    return out


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(backup_dir, paths):
    bd = Path(backup_dir); bd.mkdir(parents=True, exist_ok=True)
    for p in map(Path, paths):
        b = bd / p.name
        if not b.exists():
            shutil.copy2(p, b)
        before = sha(p)
        assert sha(b) == before or "nrc_redacted" in json.loads(p.read_text()).get("summary", {}), "backup mismatch"
        p.write_text(json.dumps(redact(json.loads(b.read_text())), indent=2) + "\n")
        print(p.name, "sha_before", before[:12], "backup", sha(b)[:12], "after", sha(p)[:12])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
