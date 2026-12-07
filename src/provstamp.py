"""Process-start provenance stamp.

Captures git HEAD, dirty flag and the git blob sha of running source files when
this module is first imported (process start for any script importing it at the
top), so a sidecar written hours later still records the code that actually ran.
Stdlib only. Sidecar fields are additive: start_git_hash, start_git_dirty,
start_source_blobs, start_time_utc.
"""
from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent


def _git(*a: str) -> str:
    """Run git; fail closed (raise) on OSError or non-zero exit -- never stamp an empty hash."""
    try:
        r = subprocess.run(["git", *a], cwd=_ROOT, capture_output=True, text=True)
    except OSError as e:
        raise RuntimeError(f"provstamp: git unavailable ({e}); refusing to stamp provenance") from e
    if r.returncode != 0:
        raise RuntimeError(f"provstamp: `git {' '.join(a)}` exited {r.returncode}: {r.stderr.strip()}; "
                           "refusing to stamp provenance")
    return r.stdout.strip()


def _blob(path) -> str:
    return _git("hash-object", str(path))   # blob sha of the on-disk bytes now


_STATE = dict(start_git_hash=_git("rev-parse", "HEAD"),
              start_git_dirty=bool(_git("status", "--porcelain")),
              start_source_blobs={}, start_time_utc=datetime.now(timezone.utc).isoformat())


def register(path) -> None:
    """Record the blob sha of a source file as it is at this moment (idempotent)."""
    p = Path(path).resolve()
    try:
        key = str(p.relative_to(_ROOT))
    except ValueError:
        key = str(p)
    _STATE["start_source_blobs"].setdefault(key, _blob(p))


_main = getattr(sys.modules.get("__main__"), "__file__", None)
if _main:
    register(_main)
register(__file__)


def start_stamp() -> dict:
    return dict(_STATE, start_source_blobs=dict(_STATE["start_source_blobs"]))
