#!/usr/bin/env python3
"""Join the sharded in-browser scorer model and lay the scorer out for the site exporter.

The scorer model (onnx/model_quantized.onnx, about 348 MB) is larger than git's 100 MiB file limit, so the
repository stores it as numbered parts next to scorer/shards.json:

    {"file": "onnx/model_quantized.onnx", "size": N, "sha256": "<whole file>",
     "parts": [{"name": "model_quantized.onnx.part0", "size": N0, "sha256": "..."}, ...]}

This script checks every part (size and sha256), joins them in order, checks the whole file against shards.json
AND against the pins in outputs/eval/scorer_wint8_fidelity.json (artifact_sha256), checks the other pinned scorer
files the same way, and writes them into OUT in the layout that `src/export_static_site.py --publish-scorer OUT`
reads. It refuses missing parts, extra parts, unknown files, symlinks and any name that could leave the folder.
Standard library only; the output is byte-for-byte deterministic.

    python scripts/assemble_scorer.py --out SCRATCH/scorer_src      # assemble + verify
    python scripts/assemble_scorer.py --check                       # verify only, nothing written
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SCORER = ROOT / 'scorer'
DEFAULT_REPORT = ROOT / 'outputs/eval/scorer_wint8_fidelity.json'
SHARDS_JSON = 'shards.json'
SHARDED = 'onnx/model_quantized.onnx'
MODEL_DIR = 'C1_wint8_pc'
DIST = 'vendor_src/package/dist'
# file under scorer/ -> (path the exporter reads under its --publish-scorer DIR, key in the report's artifact_sha256 or None)
LAYOUT = {
    'config.json': (MODEL_DIR + '/config.json', 'config.json'),
    'tokenizer.json': (MODEL_DIR + '/tokenizer.json', 'tokenizer.json'),
    'tokenizer_config.json': (MODEL_DIR + '/tokenizer_config.json', 'tokenizer_config.json'),
    'special_tokens_map.json': (MODEL_DIR + '/special_tokens_map.json', None),
    SHARDED: (MODEL_DIR + '/model.onnx', 'model.onnx'),
    'transformers.min.js': (DIST + '/transformers.min.js', 'transformers.min.js'),
    'ort-wasm-simd-threaded.jsep.mjs': (DIST + '/ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.mjs'),
    'ort-wasm-simd-threaded.jsep.wasm': (DIST + '/ort-wasm-simd-threaded.jsep.wasm', 'ort-wasm-simd-threaded.jsep.wasm'),
    'LICENSE-transformers.txt': ('vendor_src/package/LICENSE', None),
}
# files the exporter generates itself; they may sit in scorer/ but are not inputs
GENERATED = frozenset({'NOTICE.txt', 'fidelity.json'})
HEX64 = re.compile(r'[0-9a-f]{64}')
CHUNK = 1 << 20


class Refused(Exception):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(CHUNK), b''):
            h.update(block)
    return h.hexdigest()


def _regular(path, what):
    if path.is_symlink() or not path.is_file():
        raise Refused('%s is missing or not a regular file: %s' % (what, path.name))
    return path


def load_shards(scorer):
    """Validate scorer/shards.json; return (whole size, whole sha256, [(name, size, sha256), ...]) in join order."""
    try:
        doc = json.loads(_regular(scorer / SHARDS_JSON, SHARDS_JSON).read_text(encoding='utf-8'))
    except ValueError as e:
        raise Refused('%s is not valid JSON (%s)' % (SHARDS_JSON, e))
    if not isinstance(doc, dict) or set(doc) != {'file', 'size', 'sha256', 'parts'}:
        raise Refused('%s must hold exactly the keys file, size, sha256, parts' % SHARDS_JSON)
    if doc['file'] != SHARDED:
        raise Refused('%s names %r; only %r is sharded' % (SHARDS_JSON, doc['file'], SHARDED))
    size, whole = doc['size'], doc['sha256']
    if type(size) is not int or size <= 0 or not isinstance(whole, str) or not HEX64.fullmatch(whole):
        raise Refused('%s: bad whole-file size or sha256' % SHARDS_JSON)
    parts = doc['parts']
    if not isinstance(parts, list) or not parts:
        raise Refused('%s: parts must be a non-empty list' % SHARDS_JSON)
    base = re.escape(SHARDED.rsplit('/', 1)[1])
    out = []
    for i, p in enumerate(parts):
        if not isinstance(p, dict) or set(p) != {'name', 'size', 'sha256'}:
            raise Refused('%s: part %d must hold exactly name, size, sha256' % (SHARDS_JSON, i))
        name, psize, psha = p['name'], p['size'], p['sha256']
        m = re.fullmatch(base + r'\.part(0|[1-9][0-9]*)', name) if isinstance(name, str) else None
        if not m:
            raise Refused('%s: part %d has a bad name %r' % (SHARDS_JSON, i, name))
        if int(m.group(1)) != i:
            raise Refused('%s: part %d is named %r; parts must be listed part0, part1, ... in order' % (SHARDS_JSON, i, name))
        if type(psize) is not int or psize <= 0 or not isinstance(psha, str) or not HEX64.fullmatch(psha):
            raise Refused('%s: part %s has a bad size or sha256' % (SHARDS_JSON, name))
        out.append((name, psize, psha))
    if sum(s for _, s, _ in out) != size:
        raise Refused('%s: part sizes add up to %d, not %d' % (SHARDS_JSON, sum(s for _, s, _ in out), size))
    return size, whole, out


def load_pins(report):
    try:
        pins = json.loads(Path(report).read_text(encoding='utf-8'))['artifact_sha256']
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused('cannot read artifact_sha256 from %s (%s)' % (report, e))
    if not isinstance(pins, dict):
        raise Refused('artifact_sha256 in %s is not an object' % report)
    for _, key in LAYOUT.values():
        if key is not None and not (isinstance(pins.get(key), str) and HEX64.fullmatch(pins[key])):
            raise Refused('%s has no sha256 pin for %s' % (report, key))
    return pins


def check_tree(scorer, parts):
    """Exactly the expected files: the unsharded LAYOUT files, the parts, shards.json and the generated extras."""
    sub = SHARDED.rsplit('/', 1)[0]
    allowed_top = {k for k in LAYOUT if '/' not in k} | GENERATED | {SHARDS_JSON, sub}
    for entry in sorted(os.listdir(scorer)):
        if entry not in allowed_top:
            raise Refused('unexpected entry in the scorer folder: %s' % entry)
    if (scorer / sub).is_symlink() or not (scorer / sub).is_dir():
        raise Refused('%s/ is missing or not a directory' % sub)
    want = {n for n, _, _ in parts}
    have = set(os.listdir(scorer / sub))
    if have - want:
        raise Refused('extra file(s) in %s/: %s' % (sub, ', '.join(sorted(have - want))))
    if want - have:
        raise Refused('missing part(s) in %s/: %s' % (sub, ', '.join(sorted(want - have))))
    for rel in LAYOUT:
        if rel != SHARDED:
            _regular(scorer / rel, rel)


def assemble(scorer=DEFAULT_SCORER, report=DEFAULT_REPORT, out=None):
    """Verify the scorer folder and, unless out is None, write the exporter layout into out. Returns {dest: sha256}."""
    scorer = Path(scorer)
    size, whole, parts = load_shards(scorer)
    pins = load_pins(report)
    if whole != pins['model.onnx']:
        raise Refused('%s whole sha256 differs from the model.onnx pin in %s' % (SHARDS_JSON, Path(report).name))
    check_tree(scorer, parts)
    if out is not None:
        out = Path(out)
        if out.exists() and (out.is_symlink() or not out.is_dir() or any(out.iterdir())):
            raise Refused('output %s exists and is not an empty directory' % out)
    sub = scorer / SHARDED.rsplit('/', 1)[0]
    for name, psize, psha in parts:
        p = _regular(sub / name, name)
        if p.stat().st_size != psize:
            raise Refused('%s is %d bytes, shards.json says %d' % (name, p.stat().st_size, psize))
        if sha256_file(p) != psha:
            raise Refused('%s sha256 differs from shards.json' % name)
    done = {}
    for rel in sorted(LAYOUT):
        if rel == SHARDED:
            continue
        key = LAYOUT[rel][1]
        got = sha256_file(scorer / rel)
        if key is not None and got != pins[key]:
            raise Refused('%s sha256 differs from its pin in %s' % (rel, Path(report).name))
        done[rel] = got
    # join the parts (streamed), hashing as we go
    h, n, dst, fh = hashlib.sha256(), 0, None, None
    if out is not None:
        dst = out / LAYOUT[SHARDED][0]
        dst.parent.mkdir(parents=True, exist_ok=True)
        fh = open(dst, 'wb')
    try:
        for name, _, _ in parts:
            with open(sub / name, 'rb') as f:
                for block in iter(lambda: f.read(CHUNK), b''):
                    h.update(block); n += len(block)
                    if fh: fh.write(block)
    finally:
        if fh: fh.close()
    if n != size or h.hexdigest() != whole:
        if dst is not None: dst.unlink()
        raise Refused('joined %s: %d bytes, sha256 %s; expected %d bytes, %s' % (SHARDED, n, h.hexdigest(), size, whole))
    done[SHARDED] = whole
    if out is not None:
        for rel in sorted(done):
            if rel == SHARDED:
                continue
            target = out / LAYOUT[rel][0]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes((scorer / rel).read_bytes())
            if sha256_file(target) != done[rel]:
                raise Refused('copy of %s changed while writing' % rel)
    return done


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--scorer', default=str(DEFAULT_SCORER), help='sharded scorer folder (default: scorer/)')
    ap.add_argument('--report', default=str(DEFAULT_REPORT), help='fidelity report holding artifact_sha256 pins')
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--out', help='empty or new directory to write the exporter input layout into')
    g.add_argument('--check', action='store_true', help='verify only; write nothing')
    args = ap.parse_args(argv)
    try:
        done = assemble(args.scorer, args.report, None if args.check else args.out)
    except Refused as e:
        print('assemble_scorer: REFUSED: %s' % e, file=sys.stderr)
        return 1
    print('assemble_scorer: %d files verified%s' % (len(done), '' if args.check else ', written to %s' % args.out))
    return 0


if __name__ == '__main__':
    sys.exit(main())
