"""built index.html carries content-hash ?v= on local assets; hero lockup and brand have inline fallbacks."""
import hashlib
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
import export_static_site as ex  # noqa: E402


@pytest.fixture(scope='module')
def site(tmp_path_factory):
    out = tmp_path_factory.mktemp('build') / 'site'
    ex.main(['--out', str(out)])
    return out


def test_every_local_asset_ref_has_content_hash(site):
    html = (site / 'index.html').read_text(encoding='utf-8')
    refs = re.findall(r'\b(?:href|src)="([^"#:]+\.(?:css|js|svg))(\?[^"]*)?"', html)
    assert {r[0] for r in refs} >= {'main.css', 'favicon.svg', 'js/theme.js', 'js/main.js', 'js/live.js', 'js/static_mode.js'}
    for path, q in refs:
        assert q == '?v=' + hashlib.sha256((site / path).read_bytes()).hexdigest()[:8], path


def test_hash_changes_with_content(tmp_path):
    (tmp_path / 'main.css').write_text('a{}')
    h1 = ex.cache_bust('<link href="main.css">', tmp_path)
    (tmp_path / 'main.css').write_text('b{}')
    assert h1 != ex.cache_bust('<link href="main.css">', tmp_path)
    assert ex.cache_bust('<a href="#x"><a href="https://e.org/a.js">', tmp_path) == '<a href="#x"><a href="https://e.org/a.js">'


def test_inline_fallbacks(site):
    html = (site / 'index.html').read_text(encoding='utf-8')
    m = re.search(r'<svg class="hero-lockup"[^>]*>', html)
    assert 'style="max-width:100%;height:auto"' in m.group(0) and 'width="457"' in m.group(0) and 'height="124"' in m.group(0)
    assert html.count('<span class="brand-name" style="display:block">') == 2
    assert html.count('<span class="brand-sub" style="display:block">') == 2
    assert 'overflow-wrap:anywhere' in html
