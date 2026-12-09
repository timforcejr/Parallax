"""Tests for the public repository's root files: scripts/assemble_scorer.py, the two workflows, and the text files
(README.md, LICENSE, THIRD_PARTY_NOTICES.md, AI_USAGE.md, Makefile).

Works in two places: here the files live under public_repo_template/; in the public repository they sit at the root.
All fixtures are invented and written under tmp_path.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import re
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]
TEMPLATE = ROOT / 'public_repo_template' if (ROOT / 'public_repo_template').is_dir() else ROOT
ABOUT = ROOT / 'demo/designs/main/about.html'
TEXT_FILES = ['README.md', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'AI_USAGE.md', 'Makefile', '.gitignore', '.gitattributes',
              '.github/workflows/pages.yml', '.github/workflows/tests.yml', 'scripts/assemble_scorer.py']


def _load():
    spec = importlib.util.spec_from_file_location('assemble_scorer_under_test', TEMPLATE / 'scripts/assemble_scorer.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


A = _load()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


# ---------- assemble_scorer.py with a tiny fake shard set ----------

def _fake(tmp_path, n_parts=3):
    """A tiny invented scorer folder (shards + shards.json) and a matching pin report. Returns (scorer, report, files)."""
    scorer, files = tmp_path / 'scorer', {}
    (scorer / 'onnx').mkdir(parents=True)
    model = bytes(range(256)) * 7 + b'tail'
    for rel in A.LAYOUT:
        if rel != A.SHARDED:
            files[rel] = ('fake ' + rel + '\n').encode()
            (scorer / rel).write_bytes(files[rel])
    files[A.SHARDED] = model
    step = -(-len(model) // n_parts)
    parts = []
    for i in range(n_parts):
        chunk = model[i * step:(i + 1) * step]
        name = 'model_quantized.onnx.part%d' % i
        (scorer / 'onnx' / name).write_bytes(chunk)
        parts.append({'name': name, 'size': len(chunk), 'sha256': _sha(chunk)})
    (scorer / 'shards.json').write_text(json.dumps({'file': A.SHARDED, 'size': len(model), 'sha256': _sha(model),
                                                    'parts': parts}), encoding='utf-8')
    (scorer / 'NOTICE.txt').write_text('generated\n', encoding='utf-8')
    pins = {key: _sha(files[rel]) for rel, (_, key) in A.LAYOUT.items() if key is not None}
    report = tmp_path / 'report.json'
    report.write_text(json.dumps({'artifact_sha256': pins}), encoding='utf-8')
    return scorer, report, files


def _tree(d):
    return {str(p.relative_to(d)): p.read_bytes() for p in sorted(d.rglob('*')) if p.is_file()}


def test_assemble_writes_exporter_layout(tmp_path):
    scorer, report, files = _fake(tmp_path)
    out = tmp_path / 'out'
    assert A.main(['--scorer', str(scorer), '--report', str(report), '--out', str(out)]) == 0
    got = _tree(out)
    assert set(got) == {src for src, _ in A.LAYOUT.values()}
    for rel, (src, _) in A.LAYOUT.items():
        assert got[src] == files[rel]
    assert got['C1_wint8_pc/model.onnx'] == files[A.SHARDED]


def test_assemble_is_deterministic_and_check_writes_nothing(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    A.assemble(scorer, report, tmp_path / 'o1')
    A.assemble(scorer, report, tmp_path / 'o2')
    assert _tree(tmp_path / 'o1') == _tree(tmp_path / 'o2')
    before = sorted(p.name for p in tmp_path.iterdir())
    assert A.main(['--scorer', str(scorer), '--report', str(report), '--check']) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_layout_matches_the_exporter():
    exporter = ROOT / 'src/export_static_site.py'
    if not exporter.is_file():
        pytest.skip('exporter not present')
    text = exporter.read_text(encoding='utf-8')
    for rel, (src, key) in A.LAYOUT.items():
        assert repr(rel) in text and src.rsplit('/', 1)[1] in text, rel
        if key is not None:
            assert repr(key) in text, key


def _refused(scorer, report, tmp_path, match):
    with pytest.raises(A.Refused, match=match):
        A.assemble(scorer, report, tmp_path / 'out')


def test_refuses_missing_part(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    (scorer / 'onnx/model_quantized.onnx.part1').unlink()
    _refused(scorer, report, tmp_path, 'missing part')


def test_refuses_extra_part_and_unknown_files(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    (scorer / 'onnx/model_quantized.onnx.part3').write_bytes(b'x')
    _refused(scorer, report, tmp_path, 'extra file')
    (scorer / 'onnx/model_quantized.onnx.part3').unlink()
    (scorer / 'onnx/model_quantized.onnx').write_bytes(b'whole')
    _refused(scorer, report, tmp_path, 'extra file')
    (scorer / 'onnx/model_quantized.onnx').unlink()
    (scorer / 'stray.bin').write_bytes(b'x')
    _refused(scorer, report, tmp_path, 'unexpected entry')


def test_refuses_corrupt_part_and_wrong_whole_hash(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    p = scorer / 'onnx/model_quantized.onnx.part0'
    b = bytearray(p.read_bytes()); b[0] ^= 1; p.write_bytes(bytes(b))
    _refused(scorer, report, tmp_path, 'part0 sha256')
    scorer, report, _ = _fake(tmp_path / 'b')
    doc = json.loads((scorer / 'shards.json').read_text())
    doc['parts'][0], doc['parts'][1] = doc['parts'][1], doc['parts'][0]
    (scorer / 'shards.json').write_text(json.dumps(doc))
    _refused(scorer, report, tmp_path / 'b', 'in order')


def test_refuses_pin_mismatch(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    doc = json.loads(report.read_text()); doc['artifact_sha256']['model.onnx'] = '0' * 64
    report.write_text(json.dumps(doc))
    _refused(scorer, report, tmp_path, 'model.onnx pin')
    scorer, report, _ = _fake(tmp_path / 'b')
    (scorer / 'tokenizer.json').write_bytes(b'tampered')
    _refused(scorer, report, tmp_path / 'b', 'tokenizer.json sha256')


@pytest.mark.parametrize('name', ['../model_quantized.onnx.part0', '/model_quantized.onnx.part0',
                                  'model_quantized.onnx.part0/../x', 'model_quantized.onnx.part00', 'other.part0'])
def test_refuses_unsafe_part_names(tmp_path, name):
    scorer, report, _ = _fake(tmp_path)
    doc = json.loads((scorer / 'shards.json').read_text()); doc['parts'][0]['name'] = name
    (scorer / 'shards.json').write_text(json.dumps(doc))
    _refused(scorer, report, tmp_path, 'bad name')


def test_refuses_other_sharded_file_and_symlink(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    doc = json.loads((scorer / 'shards.json').read_text()); doc['file'] = '../onnx/model_quantized.onnx'
    (scorer / 'shards.json').write_text(json.dumps(doc))
    _refused(scorer, report, tmp_path, 'only')
    scorer, report, _ = _fake(tmp_path / 'b')
    target = tmp_path / 'b' / 'outside'
    target.write_bytes((scorer / 'onnx/model_quantized.onnx.part2').read_bytes())
    (scorer / 'onnx/model_quantized.onnx.part2').unlink()
    (scorer / 'onnx/model_quantized.onnx.part2').symlink_to(target)
    _refused(scorer, report, tmp_path / 'b', 'not a regular file')


def test_refuses_non_empty_output(tmp_path):
    scorer, report, _ = _fake(tmp_path)
    (tmp_path / 'out').mkdir(); (tmp_path / 'out/keep').write_text('x')
    _refused(scorer, report, tmp_path, 'not an empty directory')
    assert A.main(['--scorer', str(scorer), '--report', str(report), '--out', str(tmp_path / 'out')]) == 1


def test_real_shards_if_present():
    """In the public repository: the committed shards.json is consistent and every part is under 100 MiB."""
    sj = ROOT / 'scorer/shards.json'
    if not sj.is_file():
        pytest.skip('no committed scorer shards here')
    size, whole, parts = A.load_shards(ROOT / 'scorer')
    assert all(s < 100 * 1024 * 1024 for _, s, _ in parts)
    assert whole == A.load_pins(ROOT / 'outputs/eval/scorer_wint8_fidelity.json')['model.onnx']


# ---------- workflows ----------

def _wf(name):
    yaml = pytest.importorskip('yaml')
    doc = yaml.safe_load((TEMPLATE / '.github/workflows' / name).read_text(encoding='utf-8'))
    doc['on'] = doc.pop(True, doc.get('on'))          # YAML 1.1 reads the bare key `on` as True
    return doc


def _uses(job):
    return [s['uses'] for s in job['steps'] if 'uses' in s]


def _runs(job):
    return '\n'.join(s.get('run', '') for s in job['steps'])


def test_pages_workflow():
    doc = _wf('pages.yml')
    assert doc['permissions'] == {'contents': 'read'}                  # workflow level: read only
    build, deploy = doc['jobs']['build'], doc['jobs']['deploy']
    assert 'permissions' not in build                                  # the build job inherits contents: read
    assert deploy['permissions'] == {'pages': 'write', 'id-token': 'write'}   # write only where Pages is deployed
    uses = _uses(build)
    for want in ('actions/checkout@v4', 'actions/setup-python@v5', 'actions/upload-pages-artifact@v4'):
        assert want in uses, want
    assert _uses(deploy) == ['actions/configure-pages@v5', 'actions/deploy-pages@v4'] and deploy['needs'] == 'build'
    assert deploy['environment']['name'] == 'github-pages'
    py = next(s for s in build['steps'] if s.get('uses') == 'actions/setup-python@v5')
    assert str(py['with']['python-version']) == '3.11'
    run = _runs(build)
    order = [run.index(s) for s in ('scripts/assemble_scorer.py --out', 'src/export_static_site.py --out _site --publish-scorer',
                                    'src/check_public_repo.py .\n', 'src/check_public_repo.py _site\n',
                                    'src/check_public_repo.py . --git-tree')]
    assert order == sorted(order)
    assert _checkout(build)['with']['fetch-depth'] == 0               # --git-tree refuses a shallow clone
    upload = next(s for s in build['steps'] if s.get('uses') == 'actions/upload-pages-artifact@v4')
    assert upload['with']['path'] == '_site'


def test_tests_workflow():
    doc = _wf('tests.yml')
    job = doc['jobs']['test']
    assert 'actions/checkout@v4' in _uses(job) and 'actions/setup-python@v5' in _uses(job)
    run = _runs(job)
    for want in ('pytest -q src/tests', 'pytest -q tests', 'src/check_public_repo.py .\n', 'assemble_scorer.py --check'):
        assert want in run, want
    tree = next(s for s in job['steps'] if s.get('run', '').strip() == 'python src/check_public_repo.py . --git-tree')
    assert tree['if'] == "github.event_name == 'push'"                 # a pull request's merge commit is GitHub's
    assert _checkout(job)['with']['fetch-depth'] == 0                 # --git-tree refuses a shallow clone


def _checkout(job):
    return next(s for s in job['steps'] if s.get('uses') == 'actions/checkout@v4')


def test_workflow_scans_use_the_checker_arguments():
    """Every check_public_repo.py call passes a directory the checker accepts and only its real options."""
    for name in ('pages.yml', 'tests.yml'):
        for line in _runs(_wf(name)['jobs']['build' if name == 'pages.yml' else 'test']).splitlines():
            if 'check_public_repo.py' in line:
                args = line.split('check_public_repo.py', 1)[1].split()
                assert args and args[0] in ('.', '_site') and set(args[1:]) <= {'--git-tree'}, line


def test_gitignore_and_gitattributes():
    ign = (TEMPLATE / '.gitignore').read_text(encoding='utf-8').splitlines()
    for want in ('_site/', '.scorer_src/', '__pycache__/', '.pytest_cache/'):
        assert want in ign, want
    assert not [ln for ln in ign if ln.strip() and not ln.startswith('#') and ('wasm' in ln or 'mjs' in ln or 'scorer/' == ln.strip())]
    attr = (TEMPLATE / '.gitattributes').read_text(encoding='utf-8')
    assert 'lfs' not in attr.lower()
    rules = [ln.split() for ln in attr.splitlines() if ln.strip() and not ln.startswith('#')]
    assert ['scorer/onnx/model_quantized.onnx.part*', 'binary'] in rules


def test_workflows_pin_major_tags_and_use_no_secrets():
    for name in ('pages.yml', 'tests.yml'):
        text = (TEMPLATE / '.github/workflows' / name).read_text(encoding='utf-8')
        assert 'secrets.' not in text and 'lfs: true' not in text and 'pull_request_target' not in text
        for ref in re.findall(r'uses:\s*(\S+)', text):
            assert re.fullmatch(r'actions/[a-z-]+@v\d+', ref), ref


def test_workflows_pass_the_scanner_workflow_rules():
    cpr = _scanner()
    for name in ('pages.yml', 'tests.yml'):
        rel = '.github/workflows/' + name
        assert cpr.text_hits(rel, (TEMPLATE / rel).read_text(encoding='utf-8')) == [], name


def test_makefile_targets():
    text = (TEMPLATE / 'Makefile').read_text(encoding='utf-8')
    for t in ('site', 'test', 'scan', 'shards-check'):
        assert re.search(r'^%s:' % re.escape(t), text, re.M), t
    assert 'src/check_public_repo.py .\n' in text and 'src/check_public_repo.py . --git-tree' in text
    site = text[text.index('\nsite:'):text.index('\ntest:')]
    assert site.rstrip().count('rm -rf $(SCORER_SRC)') == 2         # the joined scorer never stays in the tree a scan walks


# ---------- text: no internal references ----------

# Personal names are checked by the private name scanner, which never ships (it is not in the public repository); here
# the public scanner's rules (ids, hosts, services, paths, emails, secrets) and a few extra patterns run on each file.
ALLOWED_URLS = ('github.com/timforcejr/Parallax', 'timforcejr.github.io/Parallax')
PATTERNS = {
    'round id': r'\b[RP]\d{2,3}[a-z]?\b',
    'email': r'[\w.+-]+@[\w-]+\.[A-Za-z]{2,}',
    'cgnat address': r'\b100\.\d{1,3}\.\d{1,3}\.\d{1,3}\b',
    'absolute path': r'(?<![\w.:/$)-])/(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]*',
    'internal folder': r'\b(?:plans|review|running|coding)/',
}


def _scanner():
    spec = importlib.util.spec_from_file_location('check_public_repo_for_template', ROOT / 'src/check_public_repo.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def forbidden_hits(text, rel='README.md'):
    text = re.sub(r'\A#![^\n]*', '', text)          # a script's shebang line is not a path reference
    for url in ALLOWED_URLS:
        text = text.replace(url, '')
    hits = [name for name, p in PATTERNS.items() if re.search(p, text)]
    return hits + sorted({r for _, r in _scanner().text_hits(rel, text)})


@pytest.mark.parametrize('rel', TEXT_FILES)
def test_no_internal_references(rel):
    hits = forbidden_hits((TEMPLATE / rel).read_text(encoding='utf-8'), rel)
    assert not hits, '%s: %s' % (rel, hits)


@pytest.mark.parametrize('parts', [('fixed in R', '150'), ('mail x.y', '@example.org'), ('see /', 'srv/data/x'),
                                   ('via 100', '.93.4.5'), ('plans', '/next.md'), ('P', '53 note'), ('fixed in r', '150'),
                                   ('see the D', '24 run'), ('the over', 'leaf draft'), ('on git', 'lab'),
                                   ('tail', 'scale0'), ('at example d', 'ot edu')])
def test_patterns_catch_planted_offenders(parts):
    assert forbidden_hits(''.join(parts))          # joined at run time so this file stays clean


def test_this_file_is_clean():
    assert not forbidden_hits(Path(__file__).read_text(encoding='utf-8'), 'src/tests/test_public_repo_template.py')


def test_allowed_repo_urls_pass():
    assert not forbidden_hits('See https://github.com/timforcejr/Parallax and https://timforcejr.github.io/Parallax/.')


def test_license_is_mit_for_the_parallax_authors():
    text = (TEMPLATE / 'LICENSE').read_text(encoding='utf-8')
    assert text.startswith('MIT License\n') and 'Copyright (c) 2026 the Parallax authors' in text


def test_readme_points_to_licences_site_and_ai_usage():
    text = (TEMPLATE / 'README.md').read_text(encoding='utf-8')
    for want in ('https://timforcejr.github.io/Parallax/', 'LICENSE', 'THIRD_PARTY_NOTICES.md', 'AI_USAGE.md',
                 'scorer/shards.json', 'scripts/assemble_scorer.py', 'curl -I', 'single-threaded', 'footer'):
        assert want in text, want


def test_ai_usage_is_short_and_drops_unverified_claim():
    text = (TEMPLATE / 'AI_USAGE.md').read_text(encoding='utf-8')
    assert 200 <= len(text.split()) <= 400
    assert 'Cod' 'ex' in text and 'native speakers' in text
    assert 'student data' not in text
    assert 'Reported numbers come from recorded runs' in text and 'Every reported number' not in text
    assert 'A person approved every push to this repository.' in text and 'A human approved' not in text
    assert ('Example sentences were drafted by an LLM and reviewed by native speakers; three Hindi examples were contributed '
            'by a native speaker.') in ' '.join(text.split())


def test_readme_test_claim_matches_the_ci():
    text = ' '.join((TEMPLATE / 'README.md').read_text(encoding='utf-8').split())
    assert 'The tests run without any corpora' not in text
    assert 'The tests need only the packages in `requirements.txt`. They use no network' in text


def test_notices_acknowledge_sources_and_upstream_notices():
    text = ' '.join((TEMPLATE / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8').split())
    for want in ('Wikipedia', 'IndicCorp', 'the World English Bible', 'the Chinese Union Version',
                 'https://github.com/microsoft/onnxruntime/blob/main/ThirdPartyNotices.txt',
                 'adapted from the MIT-licensed Lost in Space project',
                 'https://creativecommons.org/licenses/by-nc/4.0/', 'https://creativecommons.org/licenses/by-sa/4.0/'):
        assert want in text, want
    assert 'same authors' not in text


def _about_licence_block():
    html = ABOUT.read_text(encoding='utf-8')
    m = re.search(r'<h3>Licences and credits</h3>(.*?)</div>', html, re.S)
    assert m, 'licence block not found in about.html'
    return re.sub(r'<[^>]+>', ' ', m.group(1))


def test_every_about_licence_appears_in_notices():
    if not ABOUT.is_file():
        pytest.skip('site source not present')
    block = _about_licence_block()
    notices = (TEMPLATE / 'THIRD_PARTY_NOTICES.md').read_text(encoding='utf-8')
    licences = set(re.findall(r'CC BY-[A-Z]{2}(?: \d\.\d)?|BY-SA|BY-NC|\bMIT\b|Apache[- ]2\.0|GPL[\w.-]*', block))
    assert licences >= {'CC BY-NC 4.0', 'MIT'}
    components = {c for c in ('MUSE', 'LaBSE', 'jieba-wasm', 'opencc-js', 'three.js', 'Lost in Space') if c in block}
    assert components >= {'MUSE', 'LaBSE', 'three.js', 'Lost in Space'}
    for item in sorted(licences | components):
        assert item in notices, item
    if 'Not related to the 2019 Parallax' in block:
        assert 'not related to the 2019 Parallax embedding-visualization tool' in notices
