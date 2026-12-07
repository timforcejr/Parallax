"""Toy test for src/redact_nrc_sidecars.py under private HOME/XDG/TMP."""
import json, os, sys, tempfile
from pathlib import Path
_t = tempfile.mkdtemp()
os.environ.update(HOME=_t, XDG_CACHE_HOME=_t, XDG_CONFIG_HOME=_t, TMPDIR=_t)
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import redact_nrc_sidecars as r


def test_redact():
    d = Path(_t); p = d / "s.provenance.json"
    orig = {"sha256_csv": "ab", "n_rows": 3, "summary": {"seed": 1, "top50": {"valence": [
        {"es": "mal", "en": "well", "shift": 0.9, "nrc_es": 0.077, "nrc_en": 0.5, "nrc_es_artefact": False}]}}}
    p.write_text(json.dumps(orig)); raw = p.read_bytes()
    r.main(d / "bk", [p])
    assert (d / "bk" / p.name).read_bytes() == raw
    o = json.loads(p.read_text())
    assert '"nrc_es"' not in p.read_text() and '"nrc_en"' not in p.read_text()
    assert o["sha256_csv"] == "ab" and o["summary"]["top50"]["valence"][0]["shift"] == 0.9
    r.main(d / "bk", [p])  # idempotent
    assert (d / "bk" / p.name).read_bytes() == raw


if __name__ == "__main__":
    test_redact(); print("ok")
