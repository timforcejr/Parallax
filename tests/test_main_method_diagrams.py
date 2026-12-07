"""the two
Method diagrams in demo/designs/main (and the exported public_src copy) - tests 1-14."""
import re
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
SITES = [ROOT / 'demo' / 'designs' / 'main']


@pytest.fixture(params=SITES, ids=['source'])
def site(request):
    d = request.param
    html = (d / 'index.html').read_text(encoding='utf-8')
    css = (d / 'main.css').read_text(encoding='utf-8')
    soup = BeautifulSoup(html, 'html.parser')
    return html, css, soup, soup.find('section', id='method')


def _text(el):
    return ' '.join(el.get_text(' ').split())


def test_no_frozen_no_correct_heard_or_read(site):  # 1
    _, _, _, m = site
    t = _text(m)
    assert 'frozen' not in t.lower() and 'correct' not in t.lower()
    assert t.count('heard') >= 1 and t.count('heard') == t.count('heard or read')


def test_no_team_names_in_method(site):  # 2
    t = _text(site[3])
    for name in re.findall(r'[A-Za-z]+', site[2].find('span', class_='tagline').get_text()):
        assert re.search(rf'\b{name}\b', t) is None, name
    assert 'Ascoli' in t


def test_two_svgs_with_title_and_desc(site):  # 3
    m = site[3]
    svgs = m.select('svg.dg')
    assert len(svgs) == 2
    for svg in svgs:
        assert svg.get('role') == 'img'
        kids = [c for c in svg.children if getattr(c, 'name', None)]
        lab, desc = svg['aria-labelledby'].split(), svg['aria-describedby'].split()
        assert len(lab) == 1 and len(desc) == 1
        assert kids[0].name == 'title' and kids[0].get('id') == lab[0] and kids[0].get_text().strip()
        assert kids[1].name == 'desc' and kids[1].get('id') == desc[0] and kids[1].get_text().strip()


def test_no_network_urls_in_method(site):  # 4
    m = site[3]
    for el in m.find_all(True):
        for a in ('href', 'src', 'xlink:href'):
            v = el.get(a)
            if v:
                assert not re.search(r'https?:|//', v), (el.name, v)
        for a, v in el.attrs.items():
            for u in re.findall(r'url\(([^)]*)\)', str(v)):
                assert not re.search(r'https?:|//', u), u
    for tag in ('image', 'script', 'foreignobject'):
        assert m.find(tag) is None, tag
    assert '@import' not in str(m)


def test_box_counts_and_outputs(site):  # 5
    m = site[3]
    assert len(m.select('svg.dg-l rect.dg-box')) == 10
    assert len(m.select('svg.dg-r rect.dg-box')) == 7
    r = m.select_one('svg.dg-r')
    ruler, d3 = r.select('#dgR-ruler'), r.select('#dgR-3d')
    assert len(ruler) == 1 and _text(ruler[0].find('text')) == 'The ruler'
    assert len(d3) == 1 and _text(d3[0].find('text')) == 'The 3-D view'


def test_box_labels_at_most_three_words(site):  # 6
    labels = [' '.join(t.get_text(' ').split()) for t in site[3].select('svg.dg text.dg-t')]
    assert len(labels) >= 17
    for lab in labels:
        assert 1 <= len(lab.split()) <= 3, lab


def _rule(css, sel):
    css = re.sub(r'/\*.*?\*/', '', css, flags=re.S)
    return [b for s, b in re.findall(r'([^{}]+)\{([^{}]*)\}', css) if sel in [x.strip() for x in s.split(',')]]


def test_mobile_stacking_and_sizes(site):  # 7
    _, css, _, m = site
    assert 'diagrams' in m.select_one('.method-grid')['class']
    assert re.search(r'@media\(max-width:1000px\)\{\.method-grid\.diagrams\{grid-template-columns:1fr\}\}', css)
    assert re.search(r'@media\(max-width:640px\)\{\.method-grid\.diagrams \.inspiration\{padding-inline:\.75rem\}\}', css)
    assert m.select_one('svg.dg-l')['viewbox'] == '0 0 340 290'
    assert m.select_one('svg.dg-r')['viewbox'] == '0 0 360 300'
    assert 'font-size:12px' in _rule(css, '.dg-t')[-1]
    assert 'font-size:13px' in _rule(css, '.dg-r .dg-t')[-1]
    assert '11px' in _rule(css, '.dg-lane')[-1]
    assert 'max-width:30rem' in _rule(css, '.dg')[-1]
    svgs = m.select('svg.dg')
    assert 'dg-l' in svgs[0]['class'] and 'dg-r' in svgs[1]['class']


def test_lang_rows_hook_and_citation(site):  # 8
    html, _, soup, m = site
    assert len(soup.select('tbody#lang-rows')) == 1 and m.select_one('tbody#lang-rows')
    assert html.count('Nature Communications 16, 10521') == 1
    assert len(soup.select('ul#enc')) == 1 and m.select_one('ul#enc')  # encoder strip kept (JS hook)


def test_old_bullets_gone(site):  # 9
    html, _, _, m = site
    assert m.select('ol.method-steps') == []
    assert 'Learn each language with Word2Vec' not in html
    assert 'Add context: small encoders and LaBSE' not in html


def test_unique_ids_no_hex_no_motion(site):  # 10
    _, css, soup, m = site
    ids = [el['id'] for el in soup.find_all(id=True)]
    assert len(ids) == len(set(ids))
    for svg in m.select('svg.dg'):
        for el in svg.find_all(True):
            for a in ('fill', 'stroke', 'style'):
                assert not re.search(r'#[0-9a-fA-F]{3,8}\b', el.get(a, '')), (el.name, a)
    for s, b in re.findall(r'([^{}]+)\{([^{}]*)\}', css):
        if '.dg' in s:
            assert 'animation' not in b and 'transition' not in b, s
    assert not re.search(r'@keyframes\s+dg', css)


def test_no_other_languages_in_method(site):  # 11
    t = _text(site[3]).lower()
    for w in ('spanish', 'french', 'quixote'):
        assert w not in t, w


def test_inspiration_not_lavender(site):  # 12
    css = site[1]
    bgs = [re.search(r'background:([^;}]+)', b).group(1) for b in _rule(css, '.inspiration') if 'background:' in b]
    assert bgs[-1] == 'var(--surface-2)'


def test_marker_paths_single_subpath(site):  # 13
    els = site[2].find_all(attrs={'marker-end': True})
    assert len(els) == 18
    for el in els:
        assert el.name == 'path' and len(re.findall(r'[Mm]', el['d'])) == 1, el


def test_no_links_inside_svg_img_and_reader_link_outside(site):  # 14
    _, _, soup, m = site
    for svg in soup.select('svg[role=img]'):
        assert svg.find('a') is None
    assert [a for a in m.select('a[href="#reader"]') if a.find_parent('svg') is None]
