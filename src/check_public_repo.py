"""Fail-closed scan of the public Parallax source tree (or a site built from it).

    check_public_repo.py [DIR]             # walk DIR (default: this repo; a checkout or a built site); the top-level
                                           # .git/ and __pycache__/.pytest_cache folders are not read; a built
                                           # _site/ at the top is scanned as a site (the Pages workflow output)
    check_public_repo.py DIR --git-tree    # read DIR's git objects instead: every ref (branches, tags, remotes), every
                                           # commit reachable from any ref or HEAD, its message, author/committer and tree

Exit 0 and 'public repo scan passed' when clean; otherwise one line per hit, 'path:line: rule', exit 1. The matched
text is never printed (paths are ASCII-escaped), so the output cannot echo a secret or non-Latin text.

Rules (all case-insensitive unless noted)
- emails (any address outside the reserved example.com/.org/.net domains), and spelled-out address obfuscation ('at',
  'dot' in brackets or as words);
- private-workflow references: agent-workflow folders and files, task records, work-item ids (R + 2-3 digits, also inside
  file names and identifiers, before an underscore), decision ids (D + digits), ruling ids (T + 3 or 4, G- + letters),
  waiver notes, agent attributions, private hosts, private-network names and shared-address-space (CGNAT) addresses,
  private hosting and writing services, the private report folder, the private plan file, local environment names,
  absolute paths under the home, user and storage roots and conda installs;
- secrets: GitHub, private-host and AWS token shapes, private key headers, password assignments and JSON password keys;
- restricted material markers: the private test-set name, the removed tracks, agent log names, the private scorer
  build folder name, and one withdrawn wording about a translator;
- lines over LINE_CAP characters ('long line'); every content rule runs in linear time;
- workflows (.github/workflows/*.yml): no pull_request_target trigger, no secrets.* use, no ${{ github.event.* }} or
  ${{ github.head_ref }} inside a run: script, actions only from actions/* pinned to a major tag or a commit sha (never a
  branch), top-level permissions exactly contents: read, and pages/id-token write only on a job that deploys Pages;
- files: symlinks, nested .git, file types outside ALLOWED_EXT / ALLOWED_NAMES, any file over 100 MiB, any file over
  50 MiB except the scorer shards that verify against scorer/shards.json AND the pins;
- scorer/: exactly the published scorer files (check_demo_publish.SCORER_PINS) with the onnx split into parts; every
  part matches shards.json, and the joined bytes match shards.json, SCORER_PINS and the artifact pin in
  outputs/eval/scorer_wint8_fidelity.json; pinned scorer and vendor files skip the content rules (they are verified by
  sha256 instead); so does the class report, only at demo/designs/main/report.pdf (site: report.pdf) with exactly
  check_demo_publish.REPORT_PDF_SHA256;
- git (--git-tree): read with replace objects disabled; refs other than the main branch (and its origin copy) are
  refused, and every commit reachable from any ref is still scanned; commit identities must be the public one;
- site: a repo tree is exported with its own src/export_static_site.py into a temp dir and that export is scanned by
  check_demo_publish.scan (strict); a built site (ALLOWLIST.txt + MANIFEST.sha256 at the root) is scanned by
  check_demo_publish.scan directly. The site rules are imported, never re-implemented or relaxed here.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

sys.dont_write_bytecode = True                       # scanning a tree must not add __pycache__ to it
sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_demo_publish as cdp  # noqa: E402

MIB = 1024 * 1024
HARD_CAP = 100 * MIB
SOFT_CAP = 50 * MIB
LINE_CAP = 512 * 1024                                 # characters per line (the site's one-line JSON files stay well under)
SHARDS = 'scorer/shards.json'
ONNX = 'onnx/model_quantized.onnx'
FIDELITY = 'outputs/eval/scorer_wint8_fidelity.json'
PAGES = ('index.html', 'about.html')
SITE_SRC = 'demo/designs/main/'


def _j(*parts):
    """Join fragments, so this file never spells the terms it looks for."""
    return ''.join(parts)


# The one identity allowed on public commits (the GitHub user name and its noreply address) and the one address allowed in
# a commit message: this exact trailer line.
COMMIT_IDENTITY = _j('timforcejr <timforcejr', '@', 'users.noreply.github.com>')
TRAILER = _j('Co-Authored-By: Claude <noreply', '@', 'anthropic.com>')
MAIN_REFS = ('refs/heads/main', 'refs/remotes/origin/main', 'refs/remotes/origin/HEAD')

_ID = r'(?![A-Za-z0-9])'                              # an id ends at a non-alphanumeric (so an id before '_' matches)
_ST = r'(?<![A-Za-z0-9])'
TEXT_RULES = (
    ('workflow folder', re.compile(_j('(?i)har', 'ness'))),
    ('workflow folder', re.compile(_j(r'(?i)\.jar', r'vis\b'))),
    ('workflow folder', re.compile(_j(r'(?i)(?<![\w-])\.cla', r'ude\b'))),
    ('workflow file', re.compile(_j(r'(?i)\bAGE', r'NTS\.md\b|\bCLAU', r'DE\.md\b'))),
    ('workflow file', re.compile(_j(r'(?i)\bsta', r'tus\\?\.md\b'))),
    ('task record', re.compile(_j(r'(?i)tasks_fin', 'ished'))),
    ('round id', re.compile(_j('(?i)', _ST, 'r', r'\d{2,3}[a-z]?', _ID))),
    ('decision id', re.compile(_j(_ST, 'D', r'\d{1,2}[a-z]?', _ID))),
    ('decision id', re.compile(_j('(?i)(?<=_)d', r'\d{2}[a-z]?', _ID, '|', _ST, 'd', r'\d{2}[a-z]?(?=_)'))),
    ('plan id', re.compile(_j(_ST, 'P', r'\d{2,3}[a-z]?', _ID))),
    ('ruling id', re.compile(_j(_ST, 'T', r'[34][a-z]?', _ID, r'|\bG-[A-Z]{2,}\b'))),
    ('waiver note', re.compile(_j('(?i)', 'T', 'im-wai', 'ved'))),
    ('agent attribution', re.compile(_j(r'(?i)\b(?:coder|runner|reviewer|planner|author|controller|researcher)\s*\(\s*',
                                        r'(?:cla', r'ude|cod', r'ex|gpt|gemini|opus|sonnet|haiku|fable)'))),
    ('agent attribution', re.compile(_j(r'(?i)\bcla', r'ude-(?:opus|sonnet|haiku|fable)-\d'))),
    ('private host', re.compile(_j(r'(?i)git', r'lab\.oit\.', r'duke|\bduke\.', r'edu\b'))),
    ('private host', re.compile(_j(r'\b100\.', r'(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.'))),
    ('private host', re.compile(_j(r'(?i)tail', r'(?:net|scale)'))),
    ('private host', re.compile(_j(r'(?i)cps', r'lab'))),
    ('private host', re.compile(_j(r'(?i)\bhu', r'lk\b'))),
    ('private host', re.compile(_j(r'(?i)\bd', r'cc\b'))),
    ('private service', re.compile(_j(r'(?i)git[ _-]?', r'lab'))),
    ('private service', re.compile(_j(r'(?i)over', r'leaf'))),
    ('private report path', re.compile(_j(r'(?<![\w./-])rep', r'ort/'))),
    ('private plan', re.compile(_j(r'(?i)PROJECT_', r'PLAN'))),
    ('private environment', re.compile(_j(r'(?i)ml', r'accel'))),
    ('absolute path', re.compile(_j('/ho', 'me/'))),
    ('absolute path', re.compile(_j('(?i)/Sto', 'rage'))),
    ('absolute path', re.compile(_j('/Us', r'''ers/[^/\s'"]+/'''))),
    ('absolute path', re.compile(_j(r'(?i)~/(?:mini|ana|mamba)con', r'da|/(?:mini|ana)con', r'da3/'))),
    ('obfuscated address', re.compile(_j(r'(?i)(?:\s|\[|\(|\{)(?:dot|period)(?:\s|\]|\)|\})+\s*(?:edu|com|org|net|io)\b',
                                         r'|(?:\[|\(|\{)\s*at\s*(?:\]|\)|\})|\bat\s+[\w-]+\s+dot\b'))),
    ('secret', re.compile(r'\bgh[pousr]_[A-Za-z0-9]{20,}|\bgithub_pat_[A-Za-z0-9_]{20,}')),
    ('secret', re.compile(_j(r'\bglp', r'at-[A-Za-z0-9_-]{16,}'))),
    ('secret', re.compile(_j(r'\b(?:AK', r'IA|AS', r'IA)[0-9A-Z]{16}\b'))),
    ('secret', re.compile(_j('-----BEGIN (?:[A-Z0-9]+ )*PRI', 'VATE KEY-----'))),
    ('secret', re.compile(_j(r'(?i)\bpass', r'word\s*=\s*\S'))),
    ('secret', re.compile(_j(r'''(?i)["']\s*pass''', r'''(?:word|wd|phrase)\s*["']\s*:'''))),
    ('restricted data', re.compile(_j('(?i)indi', 'c[ _-]?mt'))),
    ('removed track', re.compile(_j('(?i)bad_trans', 'lation'))),
    ('agent log', re.compile(_j('(?i)cod', 'ex'))),
    ('removed track', re.compile(_j(r'(?i)\br', r'89\b'))),
    ('scorer build dir', re.compile(_j('(?i)scorer_', 'build'))),
    ('withdrawn wording', re.compile(_j("(?i)frozen.{0,80}d['’]As", "coli|d['’]As", "coli.{0,80}frozen"))),
)
# Reserved example domains (RFC 2606) are not anyone's address; 'scheme://user@host' is a URL, not an email.
RESERVED_MAIL = re.compile(r'(?i)@(?:[\w-]+\.)*(?:example\.(?:com|org|net)|[\w-]+\.(?:test|example|invalid|localhost))$')
# The tool name may appear as a product name (capitalised, a word of its own) in these two prose files only.
TOOL_NAME_OK = {'AI_USAGE.md', 'README.md'}
TOOL_NAME = re.compile(_j(r'\bCod', r'ex\b'))

ALLOWED_EXT = frozenset({'.py', '.md', '.txt', '.json', '.html', '.css', '.js', '.mjs', '.svg', '.yml', '.yaml', '.toml', '.ini',
                         '.cfg', '.csv', '.tsv'})
ALLOWED_NAMES = frozenset({'LICENSE', 'Makefile', '.gitignore', '.gitattributes', 'MANIFEST.sha256'})
BUILT_SITE = '_site'         # a built site inside a repo checkout (the Pages workflow's output) is scanned in site mode
CACHE_DIRS = ('__pycache__', '.pytest_cache')     # interpreter/test caches in a working tree (never committed; --git-tree sees commits)
PART_NAME = re.compile(r'model_quantized\.onnx\.part[0-9]+')

# ------------------------------------------------------------------ emails, in linear time
_LOCAL = frozenset('abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._%+-')
_DOMAIN = re.compile(r'[A-Za-z0-9-]{1,63}(?:\.[A-Za-z0-9-]{1,63}){0,9}')
_TLD = re.compile(r'[A-Za-z]{2,}')


def emails(line):
    """[(start, address)] for every address in line: each '@' looks back at most 64 local-part characters and forward at
    most 10 domain labels, so the cost is linear in the line length (no backtracking over long tokens)."""
    out = []
    at = line.find('@')
    while at != -1:
        i = at
        while i > 0 and at - i < 64 and line[i - 1] in _LOCAL: i -= 1
        m = _DOMAIN.match(line, at + 1)
        if i < at and m:
            labels = m.group(0).split('.')
            k = max((n for n in range(1, len(labels)) if _TLD.fullmatch(labels[n])), default=0)
            if k: out.append((i, line[i:at + 1] + '.'.join(labels[:k + 1])))
        at = line.find('@', at + 1)
    return out


# ------------------------------------------------------------------ workflows
_RUN = re.compile(r'^(\s*)(?:-\s+)?run:\s*(.*)$')
_KEY = re.compile(r'^(\s*)(?:-\s+)?([A-Za-z0-9_-]+):\s*(.*?)\s*(?:#.*)?$')
_USES = re.compile(r'^\s*(?:-\s+)?uses:\s*["\']?([^\s"\'#]+)')
_ACTION_OK = re.compile(r'actions/[A-Za-z0-9_.-]+@(?:v\d+|[0-9a-f]{40})')
_EXPR_EVENT = re.compile(r'\$\{\{[^}]*\bgithub\.(?:event\.|head_ref\b)')
_PAGES_DEPLOY = re.compile(r'actions/deploy-pages@')


def is_workflow(rel):
    return re.fullmatch(r'(?:.*/)?\.github/workflows/[^/]+\.ya?ml', rel) is not None


def workflow_hits(text):
    """[(line, rule)] for one GitHub Actions workflow (an indentation reader for the block-style YAML the workflows use;
    anything it cannot place is checked as if it were the stricter case)."""
    out = []
    lines = text.splitlines()
    run_indent = None
    jobs_indent = job = None
    job_indent = None
    perms = []                                        # (line, scope: None=workflow or job name, {key: value})
    cur_perm = None
    deploys = set()
    for n, raw in enumerate(lines, 1):
        line = raw.rstrip()
        if not line.strip() or line.lstrip().startswith('#'): continue
        ind = len(line) - len(line.lstrip())
        if re.search(r'\bpull_request_target\b', line): out.append((n, 'workflow: pull_request_target trigger'))
        if re.search(r'\bsecrets\s*\.|\bsecrets\s*\[', line): out.append((n, 'workflow: secrets used'))
        if run_indent is not None:
            if ind > run_indent:
                if _EXPR_EVENT.search(line): out.append((n, 'workflow: event data inside run'))
                continue
            run_indent = None
        if cur_perm is not None:
            if ind > cur_perm[3]:
                m = _KEY.match(line)
                if m: cur_perm[2][m.group(2)] = m.group(3)
                else: out.append((n, 'workflow: unreadable permissions'))
                continue
            cur_perm = None
        u = _USES.match(line)
        if u:
            ref = u.group(1)
            if not _ACTION_OK.fullmatch(ref): out.append((n, 'workflow: action not from actions/* or not pinned to a tag/sha'))
            if _PAGES_DEPLOY.match(ref) and job: deploys.add(job)
        r = _RUN.match(line)
        if r:
            if _EXPR_EVENT.search(r.group(2)): out.append((n, 'workflow: event data inside run'))
            run_indent = ind
            continue
        m = _KEY.match(line)
        if not m: continue
        key, val = m.group(2), m.group(3)
        if ind == 0: jobs_indent = 0 if key == 'jobs' else None; job = None
        elif jobs_indent is not None and (job_indent is None or ind <= job_indent) and ind > jobs_indent:
            job_indent = ind; job = key
        if key == 'permissions':
            scope = None if ind == 0 else job
            if ind != 0 and job is None: out.append((n, 'workflow: unreadable permissions')); continue
            d = {}
            if val: d['*'] = val
            cur_perm = (n, scope, d, ind); perms.append(cur_perm)
    top = [p for p in perms if p[1] is None]
    if len(top) != 1 or top[0][2] != {'contents': 'read'}:
        out.append((top[0][0] if top else 1, 'workflow: top-level permissions must be exactly contents: read'))
    for n, scope, d, _ in perms:
        if scope is None: continue
        for k, v in d.items():
            ok = (k, v) == ('contents', 'read') or (scope in deploys and (k, v) in (('pages', 'write'), ('id-token', 'write')))
            if not ok: out.append((n, 'workflow: job permission broader than needed'))
    return out


# ------------------------------------------------------------------ text
def text_hits(rel, text):
    """[(line number, rule)] for one text file. rel decides the tool-name and workflow rules."""
    out = []
    base = rel.rsplit('/', 1)[-1]
    for i, line in enumerate(text.splitlines() or [''], 1):
        if len(line) > LINE_CAP: out.append((i, 'long line')); continue
        for name, rx in TEXT_RULES:
            if name == 'agent log' and base in TOOL_NAME_OK:
                if rx.search(TOOL_NAME.sub('', line)): out.append((i, name))
                continue
            if rx.search(line): out.append((i, name))
        if any(not RESERVED_MAIL.search(a) and not line[:s].endswith('://') for s, a in emails(line)):
            out.append((i, 'email'))
    if is_workflow(rel): out.extend(workflow_hits(text))
    return out


def _sha_bytes(b):
    return hashlib.sha256(b).hexdigest()


def shard_failures(files, pins=None, fidelity=None):
    """files: {rel: bytes} for every file under scorer/ (rel relative to the tree root). Returns (failures, verified part
    rels). pins: {path under scorer/: (bytes, sha256)} (default check_demo_publish.SCORER_PINS); fidelity: the parsed
    outputs/eval/scorer_wint8_fidelity.json or None if the tree has none."""
    pins = cdp.SCORER_PINS if pins is None else pins
    fails, ok_parts = [], set()
    if SHARDS not in files: return ['%s: missing' % SHARDS], ok_parts
    try:
        man = json.loads(files[SHARDS].decode('utf-8'))
        parts = man['parts']; whole_size = int(man['size']); whole_sha = man['sha256']
        assert man['file'] == ONNX and isinstance(parts, list) and parts
    except (ValueError, KeyError, TypeError, AssertionError, UnicodeError):
        return ['%s: malformed' % SHARDS], ok_parts
    want = {'scorer/' + r for r in pins if r != ONNX} | {SHARDS} | {'scorer/onnx/' + str(p.get('name')) for p in parts}
    for rel in sorted(set(files) - want): fails.append('%s: not a published scorer file' % rel)
    for rel in sorted(want - set(files)): fails.append('%s: missing' % rel)
    for r, (size, sha) in pins.items():
        rel = 'scorer/' + r
        if r == ONNX or rel not in files: continue
        if len(files[rel]) != size or _sha_bytes(files[rel]) != sha: fails.append('%s: differs from its pin' % rel)
    joined = hashlib.sha256(); total = 0; bad_part = False
    for p in parts:
        name = str(p.get('name', ''))
        rel = 'scorer/onnx/' + name
        if not PART_NAME.fullmatch(name): fails.append('%s: bad part name' % SHARDS); bad_part = True; continue
        b = files.get(rel)
        if b is None: bad_part = True; continue
        if len(b) != p.get('size') or _sha_bytes(b) != p.get('sha256'):
            fails.append('%s: differs from %s' % (rel, SHARDS)); bad_part = True; continue
        if len(b) > HARD_CAP: fails.append('%s: part over 100 MiB' % rel); bad_part = True
        joined.update(b); total += len(b); ok_parts.add(rel)
    if [p.get('name') for p in parts] != ['model_quantized.onnx.part%d' % k for k in range(len(parts))]:
        fails.append('%s: parts not named part0..partN in order' % SHARDS)
    pin_size, pin_sha = pins.get(ONNX, (None, None))
    if not bad_part:
        if total != whole_size or joined.hexdigest() != whole_sha: fails.append('%s: joined parts differ from its size/sha256' % SHARDS)
    if (whole_size, whole_sha) != (pin_size, pin_sha): fails.append('%s: whole-file pin differs from the published-scorer pin' % SHARDS)
    if fidelity is not None and fidelity.get('artifact_sha256', {}).get('model.onnx') != whole_sha:
        fails.append('%s: whole-file sha256 differs from %s' % (SHARDS, FIDELITY))
    if fails: ok_parts = set()
    return fails, ok_parts


def pinned_data():
    """Data files the publish checker already pins by sha256 (path -> sha256); they skip the content rules here (the slur
    screen list holds tokens that look like ids)."""
    return {'src/static_lens_screen.json': cdp.SCREEN_SHA256}


def _ext_ok(rel):
    base = rel.rsplit('/', 1)[-1]
    if base in ALLOWED_NAMES or rel.endswith('/LICENSE'): return True
    if PART_NAME.fullmatch(base) and rel.startswith('scorer/onnx/'): return True
    return os.path.splitext(base)[1] in ALLOWED_EXT


def pinned_files(files, site_tree):
    """(sha-pinned rels that skip the content rules, verified shard rels, failures) for a {rel: bytes} tree."""
    fails, pinned, ok_parts = [], set(), set()
    scorer = {r: b for r, b in files.items() if r.startswith('scorer/')}
    fidelity = None
    if FIDELITY in files:
        try: fidelity = json.loads(files[FIDELITY].decode('utf-8'))
        except (ValueError, UnicodeError): fails.append('%s: malformed' % FIDELITY)
    if scorer and not site_tree:
        sf, ok_parts = shard_failures(scorer, fidelity=fidelity)
        fails += sf
    if scorer:
        for r, (size, sha) in cdp.SCORER_PINS.items():
            b = scorer.get('scorer/' + r)
            if b is not None and len(b) == size and _sha_bytes(b) == sha: pinned.add('scorer/' + r)
    for r, sha in pinned_data().items():
        b = files.get(r)
        if b is not None and _sha_bytes(b) == sha: pinned.add(r)
    vendor_prefix = '' if site_tree else SITE_SRC
    rp = vendor_prefix + 'report.pdf'                  # the class report: exactly this path and cdp.REPORT_PDF_SHA256
    if files.get(rp) is not None and _sha_bytes(files[rp]) == cdp.REPORT_PDF_SHA256: pinned.add(rp)
    for r, sha in cdp.VENDOR_PINS.items():
        b = files.get(vendor_prefix + r)
        if b is not None and _sha_bytes(b) == sha: pinned.add(vendor_prefix + r)
    return pinned, ok_parts, fails


def scan_files(files, modes, site_tree):
    """files: {rel: bytes}; modes: {rel: 'file'|'link'|'git'|'dir'} for non-regular entries. Generic rules (not the site
    rules). Returns failure lines."""
    fails = []
    for rel, kind in sorted(modes.items()):
        fails.append('%s: %s' % (rel, {'link': 'symlink', 'git': 'nested git repository or submodule'}.get(kind, kind)))
    pinned, ok_parts, pf = pinned_files(files, site_tree)
    fails += pf
    for rel in sorted(files):
        b = files[rel]
        if not _ext_ok(rel) and rel not in pinned:
            fails.append('%s: file type not on the allowlist' % rel)
        if len(b) > HARD_CAP and not (site_tree and rel == 'scorer/' + ONNX and rel in pinned):
            fails.append('%s: over 100 MiB' % rel)
        elif len(b) > SOFT_CAP and rel not in ok_parts and not (site_tree and rel == 'scorer/' + ONNX and rel in pinned):
            fails.append('%s: over 50 MiB and not a verified scorer shard' % rel)
        if rel in pinned or rel in ok_parts: continue
        if b'\x00' in b[:8192]:
            fails.append('%s: binary file' % rel); continue
        text = b.decode('utf-8', errors='replace')
        for line, rule in text_hits(rel, text): fails.append('%s:%d: %s' % (rel, line, rule))
    for rel in sorted(set(files) | set(modes)):
        for _, rule in text_hits('', rel): fails.append('%s: path: %s' % (rel, rule))
    return fails


def walk(root, skip_top=()):
    """({rel: bytes}, {rel: kind}) for root; the top-level .git/ (use --git-tree to read it), cache folders and the
    top-level folders in skip_top are skipped."""
    files, modes = {}, {}
    for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
        d = Path(dirpath)
        reld = d.relative_to(root).as_posix()
        keep = []
        for n in sorted(dirnames):
            p = d / n; rel = (p.relative_to(root)).as_posix()
            if p.is_symlink(): modes[rel] = 'link'
            elif reld == '.' and (n == '.git' or n in skip_top): continue
            elif n in CACHE_DIRS: continue
            elif n == '.git': modes[rel] = 'git'
            else: keep.append(n)
        dirnames[:] = keep
        for n in sorted(filenames):
            p = d / n; rel = p.relative_to(root).as_posix()
            if p.is_symlink(): modes[rel] = 'link'; continue
            if n == '.git': modes[rel] = 'git'; continue
            if not p.is_file(): modes[rel] = 'not a regular file'; continue
            files[rel] = p.read_bytes()
    return files, modes


def git_env():
    env = dict(cdp.git_env()); env['GIT_NO_REPLACE_OBJECTS'] = '1'
    return env


def _git(root, *args, **kw):
    return subprocess.run(['git', '-C', str(root), *args], capture_output=True, check=True, env=git_env(), **kw).stdout


def git_override_failures(root):
    """Refusals if the repo can show readers other objects or history than a push sends."""
    out = []
    refs = _git(root, 'for-each-ref', '--format=%(refname)', 'refs/replace/').decode().split()
    out += ['REFUSED: replace ref %s' % r for r in refs]
    gd = Path(_git(root, 'rev-parse', '--absolute-git-dir').decode().strip())
    for n in ('info/grafts', 'shallow'):
        if (gd / n).exists(): out.append('REFUSED: .git/%s exists' % n)
    return out


def all_refs(root):
    """[(refname, object type, object id)] for every ref (heads, tags, remotes, notes, stash, ...)."""
    raw = _git(root, 'for-each-ref', '--format=%(refname)%00%(objecttype)%00%(objectname)').decode('utf-8', 'replace')
    return [tuple(ln.split('\0')) for ln in raw.splitlines() if ln]


def tree_entries(root, commit):
    """{rel: (mode, kind, oid)} for every entry of commit's tree."""
    out = {}
    for ent in filter(None, _git(root, 'ls-tree', '-r', '-z', '--full-tree', commit).split(b'\0')):
        info, path = ent.split(b'\t', 1)
        mode, kind, oid = info.decode().split()
        out[path.decode('utf-8', 'replace')] = (mode, kind, oid)
    return out


def _identity_fails(label, hdr):
    out = []
    for line in hdr.splitlines():
        if line.startswith(('author ', 'committer ', 'tagger ')):
            ident = line.split(' ', 1)[1].rsplit(' ', 2)[0]
            if ident != COMMIT_IDENTITY: out.append('%s: %s identity is not the public one' % (label, line.split(' ', 1)[0]))
    return out


def git_tree(root):
    """(failures, HEAD files {rel: bytes}, HEAD modes, other blobs {'rel@oid': bytes}) from every commit reachable from any
    ref or HEAD, read from the object store with replace objects disabled. Refs other than MAIN_REFS are refused (and still
    read); commit identities must be the public one; commit and tag messages get the text rules. Ref names are never
    printed (only their kind and object id), since a ref name can carry anything."""
    fails = git_override_failures(root)
    if fails: return fails, None, None, None
    tips = []
    for name, kind, oid in all_refs(root):
        if name not in MAIN_REFS:
            fails.append('REFUSED: extra ref (%s %s)' % (name.split('/')[1] if name.count('/') >= 2 else 'other', oid[:12]))
        if kind == 'tag':
            raw = _git(root, 'cat-file', 'tag', oid).decode('utf-8', 'replace')
            hdr, _, msg = raw.partition('\n\n')
            fails += _identity_fails('tag %s' % oid[:12], hdr)
            fails += ['tag %s:%d: %s' % (oid[:12], ln, rule) for ln, rule in text_hits('TAG_MSG', msg)]
            oid = _git(root, 'rev-parse', oid + '^{}').decode().strip()
            kind = _git(root, 'cat-file', '-t', oid).decode().strip()
        if kind == 'commit': tips.append(oid)
        elif kind != 'tag': fails.append('REFUSED: ref to a %s object (%s)' % (kind, oid[:12]))
    head = _git(root, 'rev-parse', '--verify', 'HEAD^{commit}').decode().strip()
    commits = _git(root, 'rev-list', head, *tips).decode().split()
    blobs = {}

    def blob(oid):
        if oid not in blobs: blobs[oid] = _git(root, 'cat-file', 'blob', oid)
        return blobs[oid]

    head_files, head_modes, older = {}, {}, {}
    head_tree = tree_entries(root, head)
    for rel, (mode, kind, oid) in head_tree.items():
        if mode == '120000': head_modes[rel] = 'link'
        elif mode == '160000' or kind != 'blob': head_modes[rel] = 'git'
        else: head_files[rel] = blob(oid)
    for c in commits:
        raw = _git(root, 'cat-file', 'commit', c).decode('utf-8', 'replace')
        hdr, _, msg = raw.partition('\n\n')
        fails += _identity_fails('commit %s' % c[:12], hdr)
        msg = '\n'.join('' if ln == TRAILER else ln for ln in msg.split('\n'))
        for line, rule in text_hits('COMMIT_MSG', msg): fails.append('commit %s:%d: %s' % (c[:12], line, rule))
        if c == head: continue
        for rel, (mode, kind, oid) in tree_entries(root, c).items():
            if mode in ('120000', '160000') or kind != 'blob':
                fails.append('commit %s: %s: symlink or submodule' % (c[:12], rel))
            else:
                older[(rel, oid)] = None
    head_oids = {oid for _, _, oid in head_tree.values()}
    older = {'%s@%s' % (rel, oid[:12]): blob(oid) for rel, oid in sorted(older) if oid not in head_oids}
    return fails, head_files, head_modes, older


def site_failures(root, site_tree):
    """check_demo_publish.scan on the site: a built site directly, a repo tree via a temp export with its own exporter."""
    if site_tree: return ['site: ' + f for f in cdp.scan(Path(root), strict=True)]
    exporter = Path(root) / 'src/export_static_site.py'
    if not exporter.is_file() or not (Path(root) / SITE_SRC).is_dir(): return ['site: no src/export_static_site.py or ' + SITE_SRC]
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'site'
        r = subprocess.run([sys.executable, '-B', str(exporter), '--out', str(out)], cwd=str(root), capture_output=True, text=True,
                           env=dict(os.environ, PYTHONDONTWRITEBYTECODE='1'))
        if r.returncode != 0: return ['site: export failed (exit %d)' % r.returncode]
        return ['site: ' + f for f in cdp.scan(out, strict=True)]


def check(root, git_tree_mode=False):
    root = Path(root)
    if not root.is_dir(): return ['%s: not a directory' % root]
    site_tree = (root / cdp.ALLOWLIST).is_file() and (root / cdp.MANIFEST).is_file()
    if git_tree_mode:
        try:
            fails, files, modes, older = git_tree(root)
        except (OSError, subprocess.CalledProcessError, ValueError, IndexError):
            return ['git-tree read failed (not a git repository, or no HEAD)']
        if files is None: return fails
        site_tree = cdp.ALLOWLIST in files and cdp.MANIFEST in files
        fails += scan_files(files, modes, site_tree)
        for key, b in sorted(older.items()):            # blobs only in other commits: content rules and size caps
            if len(b) > SOFT_CAP: fails.append('%s: over 50 MiB in history' % key)
            elif b'\x00' not in b[:8192]:
                fails += ['%s:%d: %s' % (key, ln, rule) for ln, rule in text_hits(key.rsplit('@', 1)[0], b.decode('utf-8', 'replace'))]
        with tempfile.TemporaryDirectory() as tmp:
            mat = Path(tmp) / 'tree'
            for rel, b in files.items():
                p = mat / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_bytes(b)
            fails += site_failures(mat, site_tree)
        return fails
    built = root / BUILT_SITE
    nested = not site_tree and (built / cdp.ALLOWLIST).is_file() and (built / cdp.MANIFEST).is_file() and not built.is_symlink()
    files, modes = walk(root, skip_top=(BUILT_SITE,) if nested else ())
    fails = scan_files(files, modes, site_tree) + site_failures(root, site_tree)
    if nested: fails += [BUILT_SITE + '/' + f for f in check(built)]   # the Pages build output, scanned as a built site
    return fails


def main(argv=None):
    ap = argparse.ArgumentParser(description='scan the public repo tree (or a built site) before it is pushed or deployed')
    ap.add_argument('dir', nargs='?', default=str(Path(__file__).resolve().parents[1]),
                    help='tree to scan (default: the repo this script is in; a built _site/ in it is scanned as a site)')
    ap.add_argument('--git-tree', action='store_true', help='read the git objects of every ref instead of the working tree')
    a = ap.parse_args(argv)
    fails = check(a.dir, a.git_tree)
    for f in fails: print(f.encode('ascii', 'backslashreplace').decode('ascii'))
    if not fails: print('public repo scan passed')
    return int(bool(fails))


if __name__ == '__main__': sys.exit(main())
