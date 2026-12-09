"""
    export_static_site.py --out public_src
    export_static_site.py --out SCRATCH/preview --with-scorer demo/scorer_src    # LOCAL preview only

the published site is ONLY demo/designs/main, served at the root (<out>/index.html is Main). No version bar,
entry shell or other design trees (current/fable/astra/overtone/fable2 stay in demo/designs as source/history, unpublished).
The files matched by main's PAGES_ALLOWLIST.txt are copied, the static-mode js/api.js swapped in, js/static_mode.js and the notice
footer injected into index.html, and an ALLOWLIST.txt (sha-pinned vendor files) written for src/check_demo_publish.py. Fails if
a denylisted path/content shows up or the export exceeds 20 MB (the CI pages cap). Never pushes; demo/site is never touched.

--with-scorer DIR copies the Live model runtime (the C1 model, its tokenizer/config, transformers.min.js and the ORT wasm
from the 3.8.1 tarball, a fidelity.json summary of outputs/eval/scorer_wint8_fidelity.json) into <out>/scorer/ (Main's default
./scorer/ base, resolved from the root), after the checks, sha256-verified against that report. It is NOT in ALLOWLIST.txt, so
src/check_demo_publish.py fails such a tree: local previews only. The default export (CI, public_src) never contains the model;
the page then says it is not in this build.

--publish-scorer [DIR]
(default demo/scorer_src) is the PUBLISH mode: the same copy as --with-scorer plus scorer/NOTICE.txt (LaBSE Apache-2.0 pruned int8
derivative, transformers.js Apache-2.0, onnxruntime-web MIT), then every file under <out>/scorer/ must equal check_demo_publish.SCORER_PINS
exactly (path set, bytes, sha256) and is sha-pinned in ALLOWLIST.txt; allowed into public_src. Without it the export is scorer-free
and byte-identical to before.

vendor/ files are exported only from check_demo_publish.VENDOR_PINS (sha-checked; never auto-pinned from a glob);
an --out that already holds scorer/ is refused without --publish-scorer (no silent unpublish); the 450 MiB cap is checked before
writing; fidelity.json's Hindi shift is recomputed from the report's per-pair rows for the pairs on the site only (site_pair_ids).

the in-browser draft translators are removed (page, JS, CSS and this exporter's copy step); the page
links to Google Translate instead (new tab, language pair only).

--with-report [PDF] copies a paper (default main.pdf) to <out>/report.pdf (sha-pinned in ALLOWLIST.txt).
2026-12-08: the default build already ships demo/designs/main/report.pdf (PAGES_ALLOWLIST.txt) with index.html's 'Read the report
(PDF)' link to ./report.pdf; report_link puts the 'Ask the team for the PDF.' slot text back only if a build has no report.pdf.

About is a SEPARATE page, about.html (in PAGES_ALLOWLIST.txt; check_demo_publish.HTML_PAGES are the only
pages), linked from index.html's footer and linking back. Every page gets the content-hash ?v= cache-bust; only index.html gets
js/static_mode.js and the footer comment. The baked About lines (<ul id="about-data">) are gone with the generated list.

every export writes <out>/MANIFEST.sha256 (sha256sum format, sorted, one line per exported file
including ALLOWLIST.txt, excluding itself) from the exporter's own list of written files, after checking the tree holds exactly those
files; the scorer lines appear only for --publish-scorer, report.pdf whenever the export ships one (a --with-scorer preview's scorer/ is left
out, so the checker fails that tree twice). src/check_demo_publish.py and CI require the published tree to equal it exactly, and
src/manifest_diff.sh shows which published files a delivery changes.
    export_static_site.py --out DIR --write-manifest     # rewrite DIR/MANIFEST.sha256 for DIR
                                                          # as it is (no export); a scorer/
                                                          # folder is included only if it equals SCORER_PINS exactly
The delivery manifest (default site + the 11 pinned scorer files) is produced by
    export_static_site.py --out public_src --publish-scorer
ALLOWLIST.txt is written by check_demo_publish.allowlist_text, which the checker (and CI, in awk) re-derive from the
manifest and require byte for byte. For a delivery built on an existing tree (the WEIGHTS-ONLY delivery on origin's site content):
    export_static_site.py --manifest-only CLONE/public_src --publish-scorer [DIR]   # copy the 11 pinned scorer files, then write the
                                                                                    # derived ALLOWLIST.txt + MANIFEST.sha256; no site export
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_demo_publish import (ALLOWLIST, HTML_PAGES, MANIFEST, SCORER_PINS, VENDOR_PINS, allowlist_text,  # noqa: E402
                                manifest_text, read_manifest)                    # one pin table, one allowlist writer, one page list)

ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / 'demo/site'
DESIGNS = ROOT / 'demo/designs'
MAIN = DESIGNS / 'main'                                # the only published design
MAX_BYTES = 20 * 1024 * 1024
REPORT_PDF = ROOT / 'main.pdf'         # copied only with --with-report
REPORT_SLOT = '<p data-report-slot>Ask the team for the PDF.</p>'
# 2026-12-08: the class report ships by default (demo/designs/main/report.pdf, in PAGES_ALLOWLIST.txt) and index.html carries this
# plain relative link; an export without <out>/report.pdf gets the slot text back instead of a dead link.
REPORT_LINK = '<p data-report-slot><a href="./report.pdf">Read the report (PDF)</a></p>'
DENY_PATH = re.compile(r'(?i)Indic[M]T|toxic|r[8]9|code[x]\.log|statu[s]\.md|bad[_]translation|\.env|token|\.bin$|\.vocab\.json$|calibration|\.png$|README')
DENY_TEXT = re.compile(r'(?i)Indic[M]T|code[x]\.log|statu[s]\.md|bad[_]translation|/Stor[a]ge/|BEGIN [A-Z ]*PRIVATE KEY')
SCORER_MODEL = 'C1_wint8_pc'                       # gate-v2 PASS candidate (outputs/eval/scorer_wint8_fidelity.json)
SCORER_DIST = 'vendor_src/package/dist'            # @huggingface/transformers 3.8.1 tarball (Apache-2.0; ORT web inside is MIT)
SCORER_REPORT = ROOT / 'outputs/eval/scorer_wint8_fidelity.json'
# destination (relative to <out>/scorer/) -> (source relative to DIR, key in the report's artifact_sha256 or None)
SCORER_FILES = {
    'config.json': (SCORER_MODEL + '/config.json', 'config.json'),
    'tokenizer.json': (SCORER_MODEL + '/tokenizer.json', 'tokenizer.json'),
    'tokenizer_config.json': (SCORER_MODEL + '/tokenizer_config.json', 'tokenizer_config.json'),
    'special_tokens_map.json': (SCORER_MODEL + '/special_tokens_map.json', None),
    'onnx/model_quantized.onnx': (SCORER_MODEL + '/model.onnx', 'model.onnx'),     # transformers.js dtype q8 -> onnx/model_quantized.onnx
    'transformers.min.js': (SCORER_DIST + '/transformers.min.js', 'transformers.min.js'),
    'ort-wasm-simd-threaded.jsep.mjs': (SCORER_DIST + '/ort-wasm-simd-threaded.jsep.mjs', 'ort-wasm-simd-threaded.jsep.mjs'),
    'ort-wasm-simd-threaded.jsep.wasm': (SCORER_DIST + '/ort-wasm-simd-threaded.jsep.wasm', 'ort-wasm-simd-threaded.jsep.wasm'),
    'LICENSE-transformers.txt': ('vendor_src/package/LICENSE', None),
}
SCORER_SRC = ROOT / 'demo/scorer_src'
MAX_PUBLISH_BYTES = 450 * 1024 * 1024               # site + published scorer (the CI total cap; per-file caps in the scanner/CI)
SCORER_NOTICE = """Third-party notices for the files in this scorer/ folder (the in-browser Live model of the Drift Lens).

1. LaBSE (Language-agnostic BERT Sentence Embedding), Feng et al. 2022; weights from sentence-transformers/LaBSE.
   Licence: Apache License, Version 2.0 (full text: LICENSE-transformers.txt in this folder).
   Modified: this copy is a derivative, not the original model. The project pruned the vocabulary (501,153 to 114,620
   tokens) and quantized 48 of the 72 MatMul weight matrices to int8 (onnx/model_quantized.onnx, tokenizer.json,
   tokenizer_config.json, special_tokens_map.json, config.json). Its fidelity to the full model is summarised in fidelity.json.

2. Transformers.js (@huggingface/transformers 3.8.1): transformers.min.js.
   Licence: Apache License, Version 2.0 (full text: LICENSE-transformers.txt in this folder). Unmodified.

3. ONNX Runtime Web (onnxruntime-web 1.22.0-dev, bundled with Transformers.js): ort-wasm-simd-threaded.jsep.wasm and
   ort-wasm-simd-threaded.jsep.mjs. Unmodified. Licence: MIT, reproduced below.

   MIT License

   Copyright (c) Microsoft Corporation

   Permission is hereby granted, free of charge, to any person obtaining a copy
   of this software and associated documentation files (the "Software"), to deal
   in the Software without restriction, including without limitation the rights
   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
   copies of the Software, and to permit persons to whom the Software is
   furnished to do so, subject to the following conditions:

   The above copyright notice and this permission notice shall be included in all
   copies or substantial portions of the Software.

   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
   SOFTWARE.

The site's own data notices (including the CC BY-NC 4.0 notice for the MUSE dictionaries) are on the site's About section.
"""


def select(site=MAIN, vendor_pins=None):
    """Files matched by PAGES_ALLOWLIST.txt. vendor/ files are never taken from a glob: exactly the
    VENDOR_PINS paths are exported, each sha256-checked; anything else under vendor/ (a dropped-in W.npz) stops the export."""
    vendor_pins = VENDOR_PINS if vendor_pins is None else vendor_pins
    rels = set()
    for line in (site / 'PAGES_ALLOWLIST.txt').read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line or line.startswith('#'): continue
        rels.update(p.relative_to(site).as_posix() for p in site.glob(line) if p.is_file() and not p.is_symlink())
    extra = sorted(r for r in rels if r.startswith('vendor/') and r not in vendor_pins)
    if extra: raise SystemExit('vendor file(s) not in check_demo_publish.VENDOR_PINS, refusing to export: ' + ', '.join(extra))
    for rel, sha in vendor_pins.items():
        f = site / rel
        if not f.is_file() or f.is_symlink() or _sha(f) != sha: raise SystemExit('vendor file missing or differs from VENDOR_PINS: ' + rel)
    rels.update(vendor_pins)
    rels.add('js/static_mode.js')
    return sorted(rels)


def write_allowlist(out):
    """ALLOWLIST.txt for out's files."""
    files = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() and p.relative_to(out).as_posix() != MANIFEST)
    (out / ALLOWLIST).write_text(allowlist_text(files, lambda rel: _sha(out / rel)), encoding='utf-8')   # pins never from a glob
    return files + ([ALLOWLIST] if ALLOWLIST not in files else [])


def write_manifest(out, rels):
    """write out/MANIFEST.sha256 for exactly rels (the files the exporter wrote). Refuses if out holds any other file, a symlink,
    or misses one of rels (the manifest is built from explicit paths, never from a glob of whatever sits in out). Returns len(rels)."""
    rels = sorted(set(rels) - {MANIFEST})
    links = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_symlink())
    if links: raise SystemExit('refusing to write %s: symlink(s) in %s: %s' % (MANIFEST, out, ', '.join(links)))
    got = sorted(p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file())
    got = [r for r in got if r != MANIFEST]
    if got != rels:
        extra, missing = sorted(set(got) - set(rels)), sorted(set(rels) - set(got))
        raise SystemExit('refusing to write %s: %s differs from the exported file list (extra %s, missing %s)' % (MANIFEST, out, extra, missing))
    try: text = manifest_text(out, rels, sha=lambda r: _sha(out / r))
    except ValueError as e: raise SystemExit(str(e))
    (out / MANIFEST).write_text(text, encoding='ascii')
    return len(rels)


def rewrite_manifest(out, pins=None):
    """--write-manifest: MANIFEST.sha256 for out as it is now (no export). A scorer/ folder is included only if it equals the
    published-scorer pins exactly (path set, bytes, sha256); anything else under scorer/ is refused."""
    pins = SCORER_PINS if pins is None else pins
    if not (out / 'ALLOWLIST.txt').is_file(): raise SystemExit('--write-manifest: %s is not an exported site (no ALLOWLIST.txt)' % out)
    rels = [p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() or p.is_symlink()]
    scorer = sorted(r[len('scorer/'):] for r in rels if r.startswith('scorer/'))
    if scorer:
        if scorer != sorted(pins): raise SystemExit('--write-manifest: %s/scorer/ is not exactly the published-scorer pins' % out)
        for rel, (size, sha) in pins.items():
            f = out / 'scorer' / rel
            if f.is_symlink() or f.stat().st_size != size or _sha(f) != sha:
                raise SystemExit('--write-manifest: scorer/%s differs from its pin (bytes/sha256)' % rel)
    links = sorted(r for r in rels if (out / r).is_symlink())
    if links: raise SystemExit('refusing to write %s: symlink(s) in %s: %s' % (MANIFEST, out, ', '.join(links)))
    return write_manifest(out, write_allowlist(out))   # ALLOWLIST.txt is derived, so it is rewritten with the manifest


_ASSET_REF = re.compile(r'\b(href|src)="([^"#?:]+\.(?:css|js|svg))"')


def cache_bust(html, out):
    """append ?v=<sha256[:8] of the file> to every local css/js/svg href/src so a stale cached asset cannot pair with new HTML."""
    def sub(m):
        f = out / m.group(2)
        if not f.is_file(): return m.group(0)
        return '%s="%s?v=%s"' % (m.group(1), m.group(2), hashlib.sha256(f.read_bytes()).hexdigest()[:8])
    return _ASSET_REF.sub(sub, html)


def report_link(html, out):
    """The 'Read the report (PDF)' link exists only when <out>/report.pdf does; otherwise the slot reads 'Ask the team for the PDF.'"""
    if (out / 'report.pdf').is_file(): return html.replace(REPORT_SLOT, REPORT_LINK, 1)
    return html.replace(REPORT_LINK, REPORT_SLOT, 1)


def source_of(rel, site=MAIN):
    """The design file exported as rel (the static-mode api.js / static_mode.js are swapped in)."""
    return {'js/api.js': site / 'static/api.js', 'js/static_mode.js': site / 'static/static_mode.js'}.get(rel, site / rel)


def build(out, site=MAIN, report=None):
    """Export the site into out (wiped first); returns every file relative to out. report: a PDF to ship as <out>/report.pdf (opt-in)."""
    if out.exists(): shutil.rmtree(out)
    out.mkdir(parents=True)
    for rel in select(site):
        if DENY_PATH.search(rel): raise SystemExit('denylisted path in allowlist: ' + rel)
        dst = out / rel; dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source_of(rel, site), dst)
    if report is not None:
        if not Path(report).is_file(): raise SystemExit('--with-report: missing ' + str(report))
        shutil.copyfile(report, out / 'report.pdf')
    pages = sorted(r for r in (p.relative_to(out).as_posix() for p in out.rglob('*.htm*')) if r.endswith(('.html', '.htm')))
    if pages != sorted(HTML_PAGES): raise SystemExit('exported pages %s differ from check_demo_publish.HTML_PAGES %s' % (pages, sorted(HTML_PAGES)))
    html = report_link((out / 'index.html').read_text(encoding='utf-8'), out)
    footer = (site / 'static/footer.html').read_text(encoding='utf-8').strip()
    if '</body>' not in html: raise SystemExit('index.html has no </body>')
    html = html.replace('</body>', '<script type="module" src="js/static_mode.js"></script>' + footer + '</body>', 1)
    (out / 'index.html').write_text(cache_bust(html, out), encoding='utf-8')
    for page in HTML_PAGES:                          # the other pages get the same cache-bust (no static_mode.js, no footer)
        if page != 'index.html': (out / page).write_text(cache_bust((out / page).read_text(encoding='utf-8'), out), encoding='utf-8')
    return write_allowlist(out)


def _sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''): h.update(chunk)
    return h.hexdigest()


def site_pair_ids(site=MAIN, lang='hi'):
    """the ranked pair ids actually on the site (examples_view/examples_en_<lang>.json 'examples')."""
    d = json.loads((site / 'examples_view' / ('examples_en_%s.json' % lang)).read_text(encoding='utf-8'))
    ids = {e['id'] for e in d['examples']}
    if not ids: raise SystemExit('no %s pairs in %s' % (lang, site))
    return ids


def hi_shift(rep, ids, lang='hi'):
    """Hindi off pairs above the faithful median, offline (cos_ref) and live (cos_int8), recomputed from the report's stored
    per-pair rows (group ranked_<lang>, labels good/bad) restricted to ids, the same rule as examples_view.rank_pair (bad > median good).
    ids=None: all rows (reproduces the report's not_gated_changes line). Fails if a site pair has no row."""
    rows = [r for r in rep.get('pairs', []) if r.get('group') == 'ranked_' + lang and r.get('label') in ('good', 'bad')]
    if ids is not None:
        missing = sorted(i for i in ids if i not in {r['id'] for r in rows})
        if missing: raise SystemExit('fidelity report has no %s row for site pair(s) %s' % (lang, ', '.join(missing)))
        rows = [r for r in rows if r['id'] in ids]
    out = {}
    for name, key in (('offline', 'cos_ref'), ('live', 'cos_int8')):
        good = sorted(r[key] for r in rows if r['label'] == 'good')
        if not good: raise SystemExit('fidelity report has no faithful %s rows' % lang)
        k = len(good); med = good[k // 2] if k % 2 else (good[k // 2 - 1] + good[k // 2]) / 2
        out[name] = sum(1 for r in rows if r['label'] == 'bad' and r[key] > med)
    return out


def add_scorer(out, src, report=SCORER_REPORT, site=MAIN):
    """copy the Live model runtime into out/scorer/ (local preview only). Returns (n files, bytes).
    fidelity.json's Hindi shift counts only the pairs on the site (site_pair_ids), recomputed from the report's rows."""
    src = Path(src); rep = json.loads(Path(report).read_text(encoding='utf-8'))
    pins = rep.get('artifact_sha256', {})
    dst_root = out / 'scorer'
    if not (out / 'index.html').is_file(): raise SystemExit('--with-scorer: no export in ' + str(out))
    total = 0
    for rel, (srel, key) in SCORER_FILES.items():
        s, d = src / srel, dst_root / rel
        if not s.is_file(): raise SystemExit('--with-scorer: missing ' + srel)
        if key is not None and _sha(s) != pins.get(key): raise SystemExit('--with-scorer: sha256 of %s differs from %s' % (srel, report))
        d.parent.mkdir(parents=True, exist_ok=True)
        if d.exists(): d.unlink()
        shutil.copyfile(s, d)                    # a real copy, never a hard link: the preview must not share inodes with DIR
        total += d.stat().st_size
    fid = {'source': 'outputs/eval/scorer_wint8_fidelity.json', 'candidate': rep.get('candidate'), 'gate': rep.get('gate'),
           'summary': {k: rep['summary'][k] for k in ('max_abs_delta', 'mean_abs_delta', 'n_pairs', 'spearman_all')},
           'hi_off_above_faithful_median': hi_shift(rep, site_pair_ids(site))}
    (dst_root / 'fidelity.json').write_text(json.dumps(fid, indent=1) + '\n', encoding='utf-8')
    return len(SCORER_FILES) + 1, total


def _copy_scorer(out, src, report, pins):
    """(re)write out/scorer/ = the pinned Live scorer from src + NOTICE.txt, verified equal to pins. Returns the file list."""
    dst = out / 'scorer'
    if dst.exists(): shutil.rmtree(dst)
    add_scorer(out, src, report)
    (dst / 'NOTICE.txt').write_text(SCORER_NOTICE, encoding='utf-8')
    got = sorted(p.relative_to(dst).as_posix() for p in dst.rglob('*') if p.is_file() or p.is_symlink())
    if got != sorted(pins): raise SystemExit('--publish-scorer: scorer/ files %s differ from the pins %s' % (got, sorted(pins)))
    for rel, (size, sha) in pins.items():
        f = dst / rel
        if f.is_symlink() or f.stat().st_size != size or _sha(f) != sha:
            raise SystemExit('--publish-scorer: scorer/%s differs from its pin (bytes/sha256)' % rel)
    return got


def manifest_only(out, src=None, report=SCORER_REPORT, pins=None):
    """--manifest-only DIR [--publish-scorer [SRC]]: for an EXISTING site tree (e.g. the delivery clone's public_src,
    origin's content), optionally (re)copy the pinned scorer into DIR/scorer/, then write the derived ALLOWLIST.txt and MANIFEST.sha256
    for DIR as it is. Site files are never re-exported or changed. A scorer/ folder must equal the pins exactly. Returns the file count."""
    pins = SCORER_PINS if pins is None else pins
    if not out.is_dir() or out.is_symlink() or not (out / 'index.html').is_file():
        raise SystemExit('--manifest-only: %s is not a site tree (no index.html)' % out)
    if src is not None: _copy_scorer(out, src, report, pins)
    rels = [p.relative_to(out).as_posix() for p in out.rglob('*') if p.is_file() or p.is_symlink()]
    scorer = sorted(r[len('scorer/'):] for r in rels if r.startswith('scorer/'))
    if scorer:
        if scorer != sorted(pins): raise SystemExit('--manifest-only: %s/scorer/ is not exactly the published-scorer pins' % out)
        for rel, (size, sha) in pins.items():
            f = out / 'scorer' / rel
            if f.is_symlink() or f.stat().st_size != size or _sha(f) != sha:
                raise SystemExit('--manifest-only: scorer/%s differs from its pin (bytes/sha256)' % rel)
    links = sorted(r for r in rels if (out / r).is_symlink())
    if links: raise SystemExit('--manifest-only: symlink(s) in %s: %s' % (out, ', '.join(links)))
    return write_manifest(out, write_allowlist(out))


def publish_scorer(out, src=SCORER_SRC, report=SCORER_REPORT, pins=None, site_files=None):
    """copy the pinned Live scorer into out/scorer/ for PUBLISHING (+ NOTICE.txt), verify the folder equals pins exactly
    (path set, bytes, sha256; default check_demo_publish.SCORER_PINS, tests pass stand-ins), re-pin ALLOWLIST.txt. Returns (n, bytes)."""
    pins = SCORER_PINS if pins is None else pins
    got = _copy_scorer(out, src, report, pins)
    dst = out / 'scorer'
    write_allowlist(out)
    if site_files is None:                           # the site part of the manifest = what build() wrote (its manifest)
        entries, bad = read_manifest(out)
        if bad: raise SystemExit('--publish-scorer: no valid %s from the export in %s (%s)' % (MANIFEST, out, bad[0]))
        site_files = entries
    write_manifest(out, [r for r in site_files if not r.startswith('scorer/')] + ['scorer/' + r for r in pins] + ['ALLOWLIST.txt'])
    return len(got), sum((dst / r).stat().st_size for r in got)


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument('--out')
    ap.add_argument('--with-scorer', metavar='DIR', help='copy the Live model runtime from DIR (demo/scorer_src) into '
                    '<out>/scorer/ for a LOCAL preview; never for public_src or CI')
    ap.add_argument('--with-report', nargs='?', const=str(REPORT_PDF), metavar='PDF',
                    help='opt-in: copy the paper (default main.pdf) to <out>/report.pdf and show the download link')
    ap.add_argument('--publish-scorer', nargs='?', const=str(SCORER_SRC), metavar='DIR',
                    help='PUBLISH the pinned Live scorer from DIR (default demo/scorer_src) into <out>/scorer/ with NOTICE.txt, '
                    'sha-pinned in ALLOWLIST.txt')
    ap.add_argument('--write-manifest', action='store_true', help='only rewrite <out>/MANIFEST.sha256 for <out> as it is (no '
                    'export; a scorer/ folder must equal SCORER_PINS). Every export writes the manifest anyway')
    ap.add_argument('--manifest-only', metavar='DIR', help='write the derived ALLOWLIST.txt and MANIFEST.sha256 for the EXISTING '
                    'tree DIR (no site export); with --publish-scorer [SRC], first (re)copy the pinned scorer into DIR/scorer/')
    args = ap.parse_args(argv)
    if args.manifest_only is not None:
        if args.out or args.with_scorer or args.with_report or args.write_manifest:
            raise SystemExit('--manifest-only DIR takes only --publish-scorer [SRC]')
        out = Path(args.manifest_only); out = out if out.is_absolute() else Path.cwd() / out
        src = None
        if args.publish_scorer:
            src = Path(args.publish_scorer); src = src if src.is_absolute() else Path.cwd() / src
        print('wrote ALLOWLIST.txt and %s for %d files in %s%s' % (MANIFEST, manifest_only(out, src), out,
                                                                   ' (pinned scorer copied)' if src else '')); return
    if not args.out: ap.error('--out is required (or --manifest-only DIR)')
    if args.write_manifest:
        if args.with_scorer or args.publish_scorer or args.with_report:
            raise SystemExit('--write-manifest takes only --out (every export writes the manifest itself)')
        out = Path(args.out); out = out if out.is_absolute() else Path.cwd() / out
        print('wrote %s for %d files in %s' % (MANIFEST, rewrite_manifest(out), out)); return
    if args.with_scorer and args.publish_scorer: raise SystemExit('--with-scorer (local preview) and --publish-scorer are exclusive')
    out = Path(args.out)
    out = out if out.is_absolute() else Path.cwd() / out
    if out.resolve() in (ROOT, SITE, ROOT / 'demo', DESIGNS, MAIN): raise SystemExit('refusing to wipe ' + str(out))
    if args.with_scorer and out.resolve() == (ROOT / 'public_src').resolve(): raise SystemExit('--with-scorer is for local previews, not public_src')
    if not args.publish_scorer and not args.with_scorer and ((out / 'scorer').exists() or (out / 'scorer').is_symlink()):
        # build() wipes out/, so a routine re-export would silently unpublish a committed scorer
        raise SystemExit('refusing: %s already holds scorer/ (the published Live scorer); re-export with --publish-scorer, or delete '
                         'that scorer/ yourself first if unpublishing is intended' % out)
    if args.publish_scorer:                          # the size cap is checked before anything is written
        site_bytes = sum(source_of(r).stat().st_size for r in select())
        if site_bytes + sum(v[0] for v in SCORER_PINS.values()) > MAX_PUBLISH_BYTES:
            raise SystemExit('export with scorer would exceed 450 MiB: about %d bytes (nothing written)' % (site_bytes + sum(v[0] for v in SCORER_PINS.values())))
    files = build(out, report=args.with_report)
    bad = [f for f in files if DENY_TEXT.search((out / f).read_text(encoding='utf-8', errors='ignore')) and not f.startswith('vendor/')]
    size = sum((out / f).stat().st_size for f in files)
    if bad: raise SystemExit('denylisted content: ' + ', '.join(bad))
    if size > MAX_BYTES: raise SystemExit('export over 20 MB: %d bytes' % size)
    write_manifest(out, files)                       # from the exporter's own file list
    print('exported %d files (main at the root), %.2f MB to %s; %s written' % (len(files), size / 1e6, out, MANIFEST))
    if args.with_scorer:
        src = Path(args.with_scorer); src = src if src.is_absolute() else Path.cwd() / src
        n, b = add_scorer(out, src)
        print('LOCAL PREVIEW ONLY: added %d Live model files (%.1f MB) under %s; not allowlisted, never publish this tree'
              % (n, b / 1e6, out / 'scorer'))
    if args.publish_scorer:
        src = Path(args.publish_scorer); src = src if src.is_absolute() else Path.cwd() / src
        n, b = publish_scorer(out, src, site_files=files)
        if size + b > MAX_PUBLISH_BYTES: raise SystemExit('export with scorer over 450 MiB: %d bytes' % (size + b))
        print('PUBLISH: added %d pinned Live scorer files (%.1f MB) under %s, sha-pinned in ALLOWLIST.txt' % (n, b / 1e6, out / 'scorer'))


if __name__ == '__main__': main()
