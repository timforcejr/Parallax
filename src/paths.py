"""Repo-root-relative path resolution. Never hardcode a home directory.

Usage:
    from paths import REPO_ROOT, DATA_RAW, DATA_CLEAN, ensure_dir
"""
from __future__ import annotations

from pathlib import Path


def _find_repo_root(start: Path) -> Path:
    """Walk up from `start` until a directory holding the repo markers."""
    for cand in [start, *start.parents]:
        if (cand / ".git").exists() and (cand / "src").is_dir():
            return cand
    # Fallback: this file lives in <root>/src/
    return Path(__file__).resolve().parent.parent


REPO_ROOT: Path = _find_repo_root(Path(__file__).resolve())

SRC = REPO_ROOT / "src"
DATA = REPO_ROOT / "data"
DATA_RAW = DATA / "raw"
DATA_CLEAN = DATA / "clean"
DATA_QUIXOTE = DATA / "quixote"
MODELS = REPO_ROOT / "models"
OUTPUTS = REPO_ROOT / "outputs"
OUTPUTS_EVAL = OUTPUTS / "eval"

LOGS = REPO_ROOT / "logs"


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


if __name__ == "__main__":
    for name in ("REPO_ROOT", "DATA_RAW", "DATA_CLEAN", "MODELS", "OUTPUTS_EVAL"):
        print(f"{name} = {globals()[name]}")
