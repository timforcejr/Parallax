"""Main hero is the Parallax lens lockup (no Overtone imprint art); header mark robust without CSS/JS."""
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


def lum(h):
    c = [int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)]
    c = [x / 12.92 if x <= .03928 else ((x + .055) / 1.055) ** 2.4 for x in c]
    return .2126 * c[0] + .7152 * c[1] + .0722 * c[2]


def ratio(a, b):
    la, lb = sorted((lum(a), lum(b)), reverse=True)
    return (la + .05) / (lb + .05)


def test_hero_is_parallax(site):
    h = (site / 'index.html').read_text(encoding='utf-8')
    assert 'imprint' not in h and 'Overtone art' not in h
    assert not (site / 'imprint.svg').exists()
    assert 'class="hero-lockup"' in h and 'Does the <em>feeling</em>' in h and 'class="cta"' in h
    assert 'Two overlapping contour drawings' not in h and 'Expression study' not in h


def test_hero_contrast():
    for fg in ('#ededf1', '#a9adba', '#a9ccff', '#6fb4ff', '#c3c6d0'):
        assert ratio(fg, '#1f1f24') >= 4.5, fg


def test_header_mark_robust(site):
    h = (site / 'index.html').read_text(encoding='utf-8')
    for m in re.findall(r'<svg class="pmark"[^>]*>', h):
        assert 'width="40"' in m and 'height="40"' in m
    assert h.count('stroke="#00539b"') >= 2 and 'fill="#dce5f0"' in h
    assert '<span class="brand-name" style="display:block">Parallax</span>' in h
    assert '<title>Parallax: cross-lingual feel</title>' in h
