"""check_public_repo.py: every rule fails on a planted offender in a scratch tree, the allowances hold, the output never
echoes the matched text. The planted terms are assembled at run time, so this file passes the scanner itself. Personal
names are not this scanner's job (a private scanner that never ships holds those rules), so no name appears here."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import check_public_repo as cpr  # noqa: E402
import check_demo_publish as cdp  # noqa: E402

J = cpr._j
SELF = Path(__file__).resolve()

# (rule, planted line). Each line must trip exactly that rule name.
PLANTS = [
    ('email', 'mail ' + J('someone', '@', 'mail.com')),
    ('workflow folder', J('see har', 'ness/plans/x.md')),
    ('workflow folder', J('cfg in .jar', 'vis/overlay.md')),
    ('workflow folder', J('hooks in .cla', 'ude/hooks')),
    ('workflow file', J('read AGE', 'NTS.md first')),
    ('workflow file', J('read CLAU', 'DE.md first')),
    ('workflow file', J('update sta', 'tus.md')),
    ('task record', J('tasks_fin', 'ished.md')),
    ('round id', J('# R', '123: a note')),
    ('round id', J('per R', '45b')),
    ('round id', J('per r', '123 lower case')),
    ('round id', J('import r', '80_ae')),
    ('round id', J('X = R', '216_FILE_CAP')),
    ('round id', J('out = tmp / "fix_r', '150"')),
    ('decision id', J('as in D', '24')),
    ('decision id', J('ctx_d', '25_sensitivity.py')),
    ('plan id', J('the P', '24 filter')),
    ('ruling id', J('rulings T', '3/T', '4')),
    ('ruling id', J('T', '4b declined')),
    ('ruling id', J('a G-', 'DL yes')),
    ('waiver note', J('a ', 'T', 'im-wai', 'ved audit')),
    ('agent attribution', J("written_by='Coder (cla", "ude-opus-5-5)'")),
    ('agent attribution', J('Reviewer (son', 'net) checked it')),
    ('private host', J('https://git', 'lab.oit.du', 'ke.edu/x')),
    ('private host', J('bind 100.', '93.1.2')),
    ('private host', J('bind 100.', '101.7.9')),
    ('private host', J('bind 100.', '64.0.1')),
    ('private host', J('the tail', 'net demo')),
    ('private host', J('on tail', 'scale0')),
    ('private host', J('ssh cps', 'lab')),
    ('private host', J('on hu', 'lk today')),
    ('private host', J('submit to d', 'cc')),
    ('private service', J('pushed to Git', 'Lab Pages')),
    ('private service', J('the over', 'leaf draft')),
    ('private report path', J('rep', 'ort/drafts/main.tex')),
    ('private plan', J('see PROJECT_', 'PLAN.md')),
    ('private environment', J('the ml', 'accel env')),
    ('absolute path', J('/ho', 'me/user/x')),
    ('absolute path', J('/Sto', 'rage/Class')),
    ('absolute path', J('/Us', 'ers/someone/work')),
    ('absolute path', J('~/mini', 'conda3/envs/x/bin/python')),
    ('obfuscated address', J('someone at example d', 'ot edu')),
    ('obfuscated address', J('someone [a', 't] example [d', 'ot] org')),
    ('secret', J('gh', 'p_') + 'A' * 36),
    ('secret', J('glp', 'at-') + 'b' * 20),
    ('secret', J('AK', 'IA') + 'ABCDEFGHIJKLMNOP'),
    ('secret', J('-----BEGIN RSA PRI', 'VATE KEY-----')),
    ('secret', J('pass', 'word=hunter2')),
    ('secret', J('{"pass', 'word": "x"}')),
    ('restricted data', J('the Indic', 'MT set')),
    ('removed track', J('bad_trans', 'lation/x')),
    ('agent log', J('cod', 'ex.log')),
    ('removed track', J('models/r', '89 x')),
    ('scorer build dir', J('demo/scorer_', 'build')),
    ('withdrawn wording', J('the frozen choice of d', "'As", 'coli')),
]


def scan(files, modes=None, site_tree=False):
    return cpr.scan_files({k: v.encode() if isinstance(v, str) else v for k, v in files.items()}, modes or {}, site_tree)


@pytest.mark.parametrize('rule,line', PLANTS, ids=['%02d' % i for i in range(len(PLANTS))])
def test_every_rule_fails_a_plant(rule, line):
    assert scan({'src/ok.py': 'x = 1\n'}) == []
    got = scan({'src/ok.py': 'x = 1\n', 'src/bad.py': 'a = 1\n# ' + line + '\n'})
    assert 'src/bad.py:2: ' + rule in got, got
    assert all(line not in g for g in got)


@pytest.mark.parametrize('line', ['x = 1', 'p95 = q[95]  # the 95th percentile', 'r2 = fit.score(x, y)', 'shape (3, 300)',
                                  'a 3-D view', 'T5 and mT5 models', "{'pass': True, 'fail': False}", 'd2 = d1 * 2',
                                  'run(force=True)', '100.0 percent', 'u@example.com'])
def test_ordinary_code_passes(line):
    assert scan({'src/ok.py': line + '\n'}) == []


def test_plants_in_a_path_name_fail():
    got = scan({J('docs/sta', 'tus.md'): 'x\n'})
    assert any('path: workflow file' in g for g in got), got
    got = scan({J('src/r', '80_ae.py'): 'x = 1\n', J('src/tests/test_main_r', '150_hero.py'): 'x = 1\n'})
    assert sum('path: round id' in g for g in got) == 2, got


def test_reserved_mail_and_url_userinfo_allowed():
    assert scan({'a.py': "x = 'u@example.com t@x.invalid'\ny = 'https://u@translate.google.com/'\n"}) == []


def test_tool_name_only_as_product_name_in_prose():
    name = J('Cod', 'ex')
    assert scan({'AI_USAGE.md': name + ' (OpenAI) was used.\n'}) == []
    assert scan({'AI_USAGE.md': name.lower() + '.log\n'}) != []
    assert scan({'src/a.py': '# ' + name + '\n'}) != []


# ------------------------------------------------------------------ linear time and long lines
def test_email_rule_is_linear_on_a_100k_token():
    for token in ('a' * 100_000, 'a' * 100_000 + '@', ('a.' * 50_000) + '@b', '@' * 100_000, 'a@' * 50_000):
        t0 = time.perf_counter()
        cpr.text_hits('src/x.py', token)
        assert time.perf_counter() - t0 < 2.0, token[:8]


def test_email_extraction_still_finds_addresses():
    got = [a for _, a in cpr.emails('x ' + J('first.last', '@', 'sub.mail.co.uk') + ' and ' + J('u', '@', 'h') + ' end')]
    assert got == [J('first.last', '@', 'sub.mail.co.uk')]


def test_long_line_finding(monkeypatch):
    monkeypatch.setattr(cpr, 'LINE_CAP', 50)
    assert scan({'a.json': '[' + '1,' * 40 + '1]\n'}) == ['a.json:1: long line']
    assert scan({'a.json': '[1, 2]\n'}) == []


# ------------------------------------------------------------------ workflows
GOOD_WF = '''name: pages
on:
  push:
    branches: [main]
permissions:
  contents: read
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - name: x
        run: |
          python a.py
          echo done
  deploy:
    needs: build
    runs-on: ubuntu-latest
    permissions:
      pages: write
      id-token: write
    steps:
      - uses: actions/deploy-pages@v4
'''


def wf(text):
    return sorted({r for _, r in cpr.text_hits('.github/workflows/x.yml', text)})


def test_good_workflow_passes():
    assert wf(GOOD_WF) == []


@pytest.mark.parametrize('old,new,rule', [
    ('  push:\n', '  pull_request_target:\n', 'workflow: pull_request_target trigger'),
    ('          echo done\n', '          echo ${{ ' + J('sec', 'rets.GITHUB_TOKEN') + ' }}\n', 'workflow: secrets used'),
    ('          echo done\n', '          echo "${{ github.event.pull_request.title }}"\n', 'workflow: event data inside run'),
    ('        run: |\n', '        run: echo "${{ github.head_ref }}"\n        x: |\n', 'workflow: event data inside run'),
    ('actions/checkout@v4', 'someone/random-action@v1', 'workflow: action not from actions/* or not pinned to a tag/sha'),
    ('actions/checkout@v4', 'actions/checkout@main', 'workflow: action not from actions/* or not pinned to a tag/sha'),
    ('actions/checkout@v4', 'actions/checkout@master', 'workflow: action not from actions/* or not pinned to a tag/sha'),
    ('permissions:\n  contents: read\njobs:', 'permissions:\n  contents: read\n  pages: write\njobs:',
     'workflow: top-level permissions must be exactly contents: read'),
    ('permissions:\n  contents: read\njobs:', 'permissions: write-all\njobs:',
     'workflow: top-level permissions must be exactly contents: read'),
    ('permissions:\n  contents: read\njobs:', 'jobs:', 'workflow: top-level permissions must be exactly contents: read'),
    ('    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4',
     '    runs-on: ubuntu-latest\n    permissions:\n      contents: write\n    steps:\n      - uses: actions/checkout@v4',
     'workflow: job permission broader than needed'),
    ('    runs-on: ubuntu-latest\n    steps:\n      - uses: actions/checkout@v4',
     '    runs-on: ubuntu-latest\n    permissions:\n      id-token: write\n    steps:\n      - uses: actions/checkout@v4',
     'workflow: job permission broader than needed'),
])
def test_workflow_rules(old, new, rule):
    assert old in GOOD_WF
    assert rule in wf(GOOD_WF.replace(old, new, 1))


def test_sha_pinned_action_is_allowed():
    assert wf(GOOD_WF.replace('actions/checkout@v4', 'actions/checkout@' + 'a' * 40)) == []


# ------------------------------------------------------------------ files
def test_file_rules(tmp_path, monkeypatch):
    got = scan({'a.bin': 'x', 'b.py': 'x\n', 'LICENSE': 'x\n', 'Makefile': 'x\n'})
    assert got == ['a.bin: file type not on the allowlist']
    assert scan({'src/x.py': b'\x00\x01'}) == ['src/x.py: binary file']
    assert scan({'a.py': 'x\n'}, {'link.py': 'link', 'sub/.git': 'git'}) == [
        'link.py: symlink', 'sub/.git: nested git repository or submodule']
    monkeypatch.setattr(cpr, 'SOFT_CAP', 10); monkeypatch.setattr(cpr, 'HARD_CAP', 20)
    assert scan({'a.txt': 'x' * 11}) == ['a.txt: over 50 MiB and not a verified scorer shard']
    assert scan({'a.txt': 'x' * 21}) == ['a.txt: over 100 MiB']


def test_walk_flags_symlinks_and_nested_git(tmp_path):
    (tmp_path / '.git').mkdir(); (tmp_path / '.git/config').write_text(J('pass', 'word=x\n'))
    (tmp_path / 'a.py').write_text('x\n'); (tmp_path / 'l.py').symlink_to(tmp_path / 'a.py')
    (tmp_path / 'sub/.git').mkdir(parents=True)
    (tmp_path / 'src/__pycache__').mkdir(parents=True); (tmp_path / 'src/__pycache__/a.pyc').write_bytes(b'\x00')
    files, modes = cpr.walk(tmp_path)
    assert sorted(files) == ['a.py'] and modes == {'l.py': 'link', 'sub/.git': 'git'}


def fake_scorer(n_parts=3):
    """A tiny published scorer: {rel: bytes} under scorer/, pins, fidelity report."""
    onnx = bytes(range(256)) * 20
    other = {r: ('%s-bytes\n' % r).encode() for r in cdp.SCORER_PINS if r != cpr.ONNX}
    pins = {r: (len(b), hashlib.sha256(b).hexdigest()) for r, b in other.items()}
    pins[cpr.ONNX] = (len(onnx), hashlib.sha256(onnx).hexdigest())
    step = -(-len(onnx) // n_parts); parts = []; files = {}
    for k in range(n_parts):
        c = onnx[k * step:(k + 1) * step]; name = 'model_quantized.onnx.part%d' % k
        files['scorer/onnx/' + name] = c
        parts.append({'name': name, 'size': len(c), 'sha256': hashlib.sha256(c).hexdigest()})
    files.update({'scorer/' + r: b for r, b in other.items()})
    files[cpr.SHARDS] = json.dumps({'file': cpr.ONNX, 'size': len(onnx), 'sha256': pins[cpr.ONNX][1], 'parts': parts}).encode()
    return files, pins, {'artifact_sha256': {'model.onnx': pins[cpr.ONNX][1]}}


def test_shards_verify_against_manifest_and_pins():
    files, pins, fid = fake_scorer()
    fails, ok = cpr.shard_failures(files, pins, fid)
    assert fails == [] and len(ok) == 3
    bad = dict(files); bad['scorer/onnx/model_quantized.onnx.part1'] = b'x' + files['scorer/onnx/model_quantized.onnx.part1'][1:]
    assert 'scorer/onnx/model_quantized.onnx.part1: differs from scorer/shards.json' in cpr.shard_failures(bad, pins, fid)[0]
    assert cpr.shard_failures(files, pins, {'artifact_sha256': {'model.onnx': '0' * 64}})[0] == [
        'scorer/shards.json: whole-file sha256 differs from outputs/eval/scorer_wint8_fidelity.json']
    other = dict(pins); other[cpr.ONNX] = (pins[cpr.ONNX][0], '1' * 64)
    assert 'scorer/shards.json: whole-file pin differs from the published-scorer pin' in cpr.shard_failures(files, other, fid)[0]
    extra = dict(files); extra['scorer/onnx/model_quantized.onnx'] = b'x'
    assert 'scorer/onnx/model_quantized.onnx: not a published scorer file' in cpr.shard_failures(extra, pins, fid)[0]
    gone = dict(files); del gone['scorer/config.json']
    assert 'scorer/config.json: missing' in cpr.shard_failures(gone, pins, fid)[0]
    swapped = dict(files); swapped['scorer/config.json'] = b'{}'
    assert 'scorer/config.json: differs from its pin' in cpr.shard_failures(swapped, pins, fid)[0]
    assert cpr.shard_failures({}, pins, fid)[0] == ['scorer/shards.json: missing']


def test_big_files_pass_only_as_verified_shards(monkeypatch):
    files, pins, fid = fake_scorer()
    monkeypatch.setattr(cdp, 'SCORER_PINS', pins)
    monkeypatch.setattr(cpr, 'SOFT_CAP', 1000)
    files[cpr.FIDELITY] = json.dumps(fid).encode()
    assert all(len(files['scorer/onnx/model_quantized.onnx.part%d' % k]) > 1000 for k in range(3))
    assert cpr.scan_files(files, {}, False) == []
    files['src/big.txt'] = b'x' * 1001
    assert cpr.scan_files(files, {}, False) == ['src/big.txt: over 50 MiB and not a verified scorer shard']
    del files['src/big.txt']
    files['scorer/onnx/model_quantized.onnx.part0'] = b'y' * 1800
    got = cpr.scan_files(files, {}, False)
    assert any('over 50 MiB' in g for g in got) and any('differs from scorer/shards.json' in g for g in got)


# ------------------------------------------------------------------ git
def git(repo, *a, env=None):
    return subprocess.run(['git', '-C', str(repo), *a], capture_output=True, check=True, text=True, env=env).stdout


IDENT = ('Example Maintainer', 'maint@example.com')


def commit_env(name=IDENT[0], email=IDENT[1]):
    import os
    return dict(os.environ, GIT_AUTHOR_NAME=name, GIT_AUTHOR_EMAIL=email, GIT_COMMITTER_NAME=name, GIT_COMMITTER_EMAIL=email,
                GIT_CONFIG_GLOBAL='/dev/null', GIT_CONFIG_NOSYSTEM='1')


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setattr(cpr, 'COMMIT_IDENTITY', '%s <%s>' % IDENT)
    monkeypatch.setattr(cpr, 'site_failures', lambda root, site_tree: [])
    r = tmp_path / 'r'; r.mkdir()
    git(r, 'init', '-q', '-b', 'main', env=commit_env())
    (r / 'a.py').write_text('x = 1\n')
    git(r, 'add', '-A', env=commit_env()); git(r, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'first', env=commit_env())
    return r


def test_public_identity_is_the_user_name_only():
    assert cpr.COMMIT_IDENTITY == 'timforcejr <timforcejr' + '@users.noreply.github.com>'


def test_git_tree_clean_repo_passes(repo):
    assert cpr.check(repo, git_tree_mode=True) == []


def test_git_tree_reads_history_identity_and_message(repo):
    (repo / 'b.py').write_text(J('# Indic', 'MT\n'))
    git(repo, 'add', '-A', env=commit_env()); git(repo, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'two', env=commit_env())
    git(repo, 'rm', '-q', 'b.py', env=commit_env())
    git(repo, '-c', 'commit.gpgsign=false', 'commit', '-qm', J('three R', '12'), env=commit_env('Some One', 'one@example.com'))
    assert cpr.check(repo) == []                                  # the working tree is clean ...
    got = cpr.check(repo, git_tree_mode=True)                    # ... the history is not
    assert any(g.startswith('b.py@') and g.endswith(': restricted data') for g in got), got
    assert any(g.endswith(':1: round id') and g.startswith('commit ') for g in got), got
    assert sum('identity is not the public one' in g for g in got) == 2, got


def test_git_tree_reads_every_ref_and_refuses_extra_refs(repo):
    """A side branch and an annotated tag are scanned and refused (a push --all/--tags/--mirror would send them)."""
    git(repo, 'checkout', '-q', '-b', 'side', env=commit_env())
    (repo / 'c.py').write_text(J('# mail ', 'someone', '@', 'mail.com\n'))
    git(repo, 'add', '-A', env=commit_env()); git(repo, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'side', env=commit_env())
    git(repo, 'checkout', '-q', 'main', env=commit_env())
    git(repo, '-c', 'tag.gpgsign=false', 'tag', '-a', 'v1', '-m', J('tag note R', '77'), env=commit_env('Some One', 'one@example.com'))
    got = cpr.check(repo, git_tree_mode=True)
    assert sum(g.startswith('REFUSED: extra ref') for g in got) == 2, got
    assert any(g.startswith('c.py@') and g.endswith(': email') for g in got), got
    assert any(g.startswith('tag ') and g.endswith(': round id') for g in got), got
    assert any(g.startswith('tag ') and 'identity is not the public one' in g for g in got), got
    assert all('side' not in g and 'v1' not in g for g in got)      # ref names are never printed


def test_git_tree_flags_symlink_and_refuses_overrides(repo):
    (repo / 'l.py').symlink_to('a.py')
    git(repo, 'add', '-A', env=commit_env()); git(repo, '-c', 'commit.gpgsign=false', 'commit', '-qm', 'link', env=commit_env())
    assert 'l.py: symlink' in cpr.check(repo, git_tree_mode=True)
    head = git(repo, 'rev-parse', 'HEAD').strip(); first = git(repo, 'rev-parse', 'HEAD~1').strip()
    git(repo, 'replace', head, first, env=commit_env())
    got = cpr.check(repo, git_tree_mode=True)
    assert len(got) == 1 and got[0].startswith('REFUSED: replace ref')


def test_main_never_echoes_the_match(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cpr, 'site_failures', lambda root, site_tree: [])
    secret = J('gh', 'p_') + 'Z' * 36
    host = J('tail', 'scale0')
    (tmp_path / 'a.py').write_text('t = "%s"\n# %s\n' % (secret, host))
    assert cpr.main([str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert 'a.py:1: secret' in out and 'a.py:2: private host' in out
    assert secret not in out and host not in out


def test_this_file_and_the_scanner_pass_their_own_rules():
    for p in (SELF, Path(cpr.__file__)):
        rel = 'src/tests/' + p.name if p == SELF else 'src/' + p.name
        assert cpr.text_hits(rel, p.read_text(encoding='utf-8')) == [], p.name


def test_built_site_inside_a_checkout_is_scanned_as_a_site(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(cpr, 'site_failures', lambda root, site_tree: calls.append((Path(root).name, site_tree)) or [])
    (tmp_path / 'a.py').write_text('x = 1\n')
    site = tmp_path / '_site'; site.mkdir()
    (site / cdp.ALLOWLIST).write_text('x\n'); (site / cdp.MANIFEST).write_text('')
    (site / 'big.onnx').write_bytes(b'\x00' * 10)
    got = cpr.check(tmp_path)
    assert calls == [(tmp_path.name, False), ('_site', True)]
    assert got and all(g.startswith('_site/') for g in got), got
    assert '_site/big.onnx: file type not on the allowlist' in got
