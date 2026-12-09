"""the Method section is "How it works", ONE overview diagram redrawn from the report's Figure 1
(fig:overview), in demo/designs/main and the exported public_src copy. Replaces the two-diagram tests (the earlier
inspiration diagram and its citation are gone from the site). The figure has a wide layout and a stacked phone layout of the
same boxes and arrows; only one is displayed at a time (CSS media query). Overflow at 390 px is checked in headless Chrome,
not here."""
import re
from pathlib import Path

import pytest
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parent.parent
SITES = [ROOT / 'demo' / 'designs' / 'main']
TEX = next((p for p in sorted((ROOT / 'report').glob('*/main.tex')) if r'\label{fig:overview}' in p.read_text(encoding='utf-8')), None)

# Figure 1 of the report, LaTeX stripped (checked against main.tex below whenever it is present)
LABELS = {
    'en': 'English corpus (Wikipedia)', 'zhc': 'Chinese corpus (Wikipedia, jieba)', 'hic': 'Hindi corpus (Wikipedia + IndicCorp)',
    'ens': 'English static space (300-d)', 'zhs': 'Chinese static space (300-d)', 'his': 'Hindi static space (300-d)',
    'proc': 'Procrustes rotation W (MUSE seed dictionary)', 'shared': 'Frozen shared 300-d space (English coordinates)',
    'tr': 'LaBSE / XLM-R (pretrained, multilingual; no rotation needed)',
    'cust': 'Small custom encoders, EN, HI, ZH (4 layers, width 384): masked LM, then mapped',
    'out': 'Word neighbourhoods Verse margins 3-D layout (display)', 'demo': 'Parallax demo'}
EDGE_LABELS = ['sentence cosine']
N_ARROWS = 11
DESC = ('Flow diagram: English, Chinese and Hindi corpora train static spaces; the Chinese and Hindi spaces pass through a '
        'Procrustes rotation into a frozen shared 300-d space in English coordinates, which small custom encoders also map into; '
        'LaBSE and XLM-R feed sentence cosines directly; outputs are word neighbourhoods, verse margins and a 3-D display used by '
        'the Parallax demo.')
CAPTION = ("System diagram. Each language's text trains its own word space, and a rotation learned from a bilingual dictionary "
           "turns the Chinese and Hindi spaces into English coordinates, so all words share one 300-d space. Small encoders map "
           "into that space, while LaBSE and XLM-R give sentence cosines directly. Word neighbourhoods, verse margins and a 3-D "
           "display come out the other end and feed the Parallax demo.")
CAP_PREFIX = 'System diagram. '      # the report's lead-in words; the site figcaption is the rest (its h2 is "How it works")
# arrow topology of Fig 1 (the 11 \draw[arr] lines), checked against the SVG path endpoints below
EDGES = [('en', 'ens'), ('zhc', 'zhs'), ('hic', 'his'), ('zhs', 'proc'), ('his', 'proc'), ('proc', 'shared'), ('ens', 'shared'),
         ('cust', 'shared'), ('shared', 'out'), ('tr', 'out'), ('out', 'demo')]
# arrows the TikZ itself draws into a box corner (proc.north west / south west; ens.east at the shared box's top edge)
CORNER_OK = {('wide', 'zhs', 'proc'), ('wide', 'his', 'proc'), ('wide', 'ens', 'shared')}
BRAIN = re.compile(r"(?i)brain|ascoli|T5-large|neural recording|\bEEG\b|\bMEG\b|signal window|Nature Communications|\b10521\b|"
                   r"heard or read|two kinds of signal|decoded word")


@pytest.fixture(params=SITES, ids=['source'])
def site(request):
    d = request.param
    html = (d / 'index.html').read_text(encoding='utf-8')
    css = (d / 'main.css').read_text(encoding='utf-8')
    soup = BeautifulSoup(html, 'html.parser')
    return html, css, soup, soup.find('section', id='method')


def _text(el):
    return ' '.join(el.get_text(' ').split())


def _brace(s, i):
    """s[i] == '{': return (content, index after the matching '}')."""
    depth, j = 0, i
    while True:
        depth += {'{': 1, '}': -1}.get(s[j], 0)
        if depth == 0:
            return s[i + 1:j], j + 1
        j += 1


def _detex(s):
    s = re.sub(r'\\textsf\{([^{}]*)\}', r'\1', s.replace('\\\\', ' '))
    s = re.sub(r'\$([^$]*)\$', r'\1', s)
    return ' '.join(s.split())


def _tex_figure():
    t = TEX.read_text(encoding='utf-8')
    lab = t.index(r'\label{fig:overview}')
    fig = t[t.rindex(r'\begin{figure*}', 0, lab):t.index(r'\end{figure*}', lab)]
    nodes = {}
    for m in re.finditer(r'\\node\[(?:[^\[\]]|\[[^\]]*\])*\]\s*\((\w+)\)\s*at\s*\([^)]*\)\s*', fig):
        nodes[m.group(1)] = _detex(_brace(fig, m.end())[0])
    edges = [_detex(x) for x in re.findall(r'\bnode\[[^\]]*\]\{([^{}]*)\}', fig)]
    n_arrows = len(re.findall(r'\\draw\[arr\]', fig))
    desc = _detex(_brace(fig, fig.index(r'\Description') + len(r'\Description'))[0])
    cap = _detex(_brace(fig, fig.index(r'\caption') + len(r'\caption'))[0])
    return nodes, edges, n_arrows, desc, cap


def test_pins_match_report_figure():
    if TEX is None:
        pytest.skip('report source not in this checkout; the pinned labels stand in')
    nodes, edges, n_arrows, desc, cap = _tex_figure()
    assert nodes == LABELS and edges == EDGE_LABELS and n_arrows == N_ARROWS
    assert desc == DESC and cap == CAPTION


def test_title_kicker_and_nav(site):
    _, _, soup, m = site
    assert _text(m.find('h2')) == 'How it works' and m.find('h2')['id'] == 'method-title'
    assert _text(m.select_one('.sys-kicker')) == 'The system'
    assert soup.select_one('nav a[href="#method"]')


def test_one_figure_two_layouts_with_report_labels(site):
    m = site[3]
    figs = m.find_all('figure')
    assert len(figs) == 1 and figs[0].get('id') == 'sys'
    svgs = m.find_all('svg')
    assert [s['class'] for s in svgs] == [['sys-svg', 'sys-wide'], ['sys-svg', 'sys-tall']]
    for svg in svgs:
        labels = {g['data-node']: _text(g.find('text')) for g in svg.select('g[data-node]')}
        assert labels == LABELS
        assert [_text(t) for t in svg.select('text.sys-edge')] == EDGE_LABELS
        assert len(svg.select('path.dg-line[marker-end]')) == N_ARROWS
        assert len(svg.select('rect.dg-box')) == len(LABELS)
        assert svg.select('g.dg-key') == svg.select('g[data-node="shared"]')


def test_accessible_name_and_text_description(site):
    _, _, soup, m = site
    for svg in m.select('svg.sys-svg'):
        assert svg.get('role') == 'img' and len(svg.get('aria-label', '').split()) >= 3
        assert svg['aria-describedby'] == 'sys-desc'
    d = soup.select('#sys-desc')
    assert len(d) == 1 and d[0].find_parent('details', class_='sys-text') and _text(d[0]) == DESC
    assert _text(m.select_one('details.sys-text summary')) == 'Text description'
    assert CAP_PREFIX + _text(m.select_one('figure#sys figcaption')) == CAPTION


def test_phone_layout_css(site):
    css = site[1]
    assert re.search(r'\.sys-tall\{display:none[;}]', css)
    assert re.search(r'@media\(max-width:960px\)\{\.sys-wide\{display:none\}\.sys-tall\{display:block\}\}', css)
    assert re.search(r'\.sys-svg\{display:block;width:100%;height:auto', css)


def test_no_brain_content_in_section_page_or_css(site):
    html, css, _, m = site
    assert not BRAIN.search(html), BRAIN.search(html)
    for gone in ('class="inspiration"', 'dgL-', 'dgR-', '<cite', 'dg-legend', 'method-grid', 'What we built', 'The inspiration'):
        assert gone not in html, gone
    for gone in ('.inspiration', '.method-grid', '.dg-lane', '.dg-sep', '.dg-dot', '.dg-a ', '.dg-legend', 'cite{'):
        assert gone not in css, gone


def test_no_brain_content_anywhere_published():
    # every text file of the site source, the exported tree and the public-repo template (vendor three.js excluded: upstream text)
    roots = [ROOT / 'demo' / 'designs' / 'main', ROOT / 'public_src', ROOT / 'public_repo_template']
    hits = []
    for r in roots:
        if not r.exists():
            continue
        for p in r.rglob('*'):
            if p.is_file() and 'vendor' not in p.parts and p.suffix in ('.html', '.css', '.js', '.json', '.md', '.txt', '.svg', '.yml', ''):
                t = p.read_text(encoding='utf-8', errors='replace')
                hits += [(str(p.relative_to(ROOT)), x.group(0)) for x in BRAIN.finditer(t)]
    assert hits == []


def test_no_correct_and_frozen_only_in_figure(site):
    t = site[3]
    txt = _text(t)
    assert re.search(r'\bcorrect\b', txt, re.I) is None
    fig = ' '.join([_text(t.find('figure')), _text(t.select_one('#sys-desc'))])
    assert txt.lower().count('frozen') == fig.lower().count('frozen') == 3      # 2 svg labels + the description, from Fig 1


def test_no_team_names_in_method(site):
    t = _text(site[3])
    for name in re.findall(r'[A-Za-z]+', site[2].find('span', class_='tagline').get_text()):
        assert re.search(rf'\b{name}\b', t) is None, name


def test_no_network_urls_in_method(site):
    m = site[3]
    for el in m.find_all(True):
        for a in ('href', 'src', 'xlink:href'):
            v = el.get(a)
            if v:
                assert not re.search(r'https?:|//', v), (el.name, v)
        for a, v in el.attrs.items():
            for u in re.findall(r'url\(([^)]*)\)', str(v)):
                assert not re.search(r'https?:|//', u), u
    for tag in ('image', 'script', 'foreignobject', 'a'):
        assert m.find('svg').find(tag) is None, tag
    assert '@import' not in str(m)


def test_js_hooks_kept(site):
    _, _, soup, m = site
    assert len(soup.select('tbody#lang-rows')) == 1 and m.select_one('.sys-more tbody#lang-rows')
    assert len(soup.select('ul#enc')) == 1 and m.select_one('.sys-more ul#enc')


def test_unique_ids_no_hex_no_motion(site):
    _, css, soup, m = site
    ids = [el['id'] for el in soup.find_all(id=True)]
    assert len(ids) == len(set(ids))
    for svg in m.select('svg'):
        for el in svg.find_all(True):
            for a in ('fill', 'stroke', 'style'):
                assert not re.search(r'#[0-9a-fA-F]{3,8}\b', el.get(a, '')), (el.name, a)
    for s, b in re.findall(r'([^{}]+)\{([^{}]*)\}', css):
        if '.dg' in s or '.sys' in s:
            assert 'animation' not in b and 'transition' not in b, s


def test_no_other_languages_in_method(site):
    t = _text(site[3]).lower()
    for w in ('spanish', 'french', 'quixote'):
        assert w not in t, w


def test_marker_paths_single_subpath(site):
    m = site[3]
    els = m.find_all(attrs={'marker-end': True})
    assert len(els) == 2 * N_ARROWS
    for svg in m.select('svg'):
        mid = svg.find('marker')['id']
        for el in svg.find_all(attrs={'marker-end': True}):
            assert el.name == 'path' and len(re.findall(r'[Mm]', el['d'])) == 1 and el['marker-end'] == f'url(#{mid})', el


def _dist_to_rect(px, py, r):
    x, y, w, h = r
    return max(x - px, 0, px - (x + w)), max(y - py, 0, py - (y + h))


def _path_ends(d):
    """Start and end point of an M/H/V/L path (absolute commands only, as the site uses)."""
    x = y = 0.0
    pts = []
    for cmd, args in re.findall(r'([MHVL])([^MHVL]*)', d):
        v = [float(n) for n in re.findall(r'-?\d+(?:\.\d+)?', args)]
        if cmd in 'ML':
            x, y = v
        elif cmd == 'H':
            x = v[0]
        else:
            y = v[0]
        pts.append((x, y))
    return pts[0], pts[-1]


def _edge_gap(pt, r):
    """(distance of pt to the rectangle, distance along its nearest side to the nearer corner)."""
    dx, dy = _dist_to_rect(pt[0], pt[1], r)
    x, y, w, h = r
    if dy == 0 and dx > 0 or (dx == 0 and dy == 0 and min(pt[0] - x, x + w - pt[0]) < min(pt[1] - y, y + h - pt[1])):
        return max(dx, dy), min(abs(pt[1] - y), abs(pt[1] - y - h))     # on a left/right side
    return max(dx, dy), min(abs(pt[0] - x), abs(pt[0] - x - w))        # on a top/bottom side


def test_arrow_endpoints_sit_on_the_right_box_edges(site):
    """No browser needed: every arrow starts on its source box and ends within the arrowhead gap of its target box, away from
    the rounded corner, in both layouts."""
    m = site[3]
    for svg in m.select('svg.sys-svg'):
        layout = 'wide' if 'sys-wide' in svg['class'] else 'tall'
        rects = {g['data-node']: tuple(float(g.rect[k]) for k in ('x', 'y', 'width', 'height')) for g in svg.select('g[data-node]')}
        rx = float(svg.select_one('rect.dg-box')['rx'])
        paths = [_path_ends(p['d']) for p in svg.select('path.dg-line[marker-end]')]
        assert len(paths) == len(EDGES)
        for src, dst in EDGES:
            hits = []
            for (a, b) in paths:
                gs, gd = _edge_gap(a, rects[src]), _edge_gap(b, rects[dst])
                if gs[0] <= 0.5 and 0 < gd[0] <= 3.5 or (gs[0] <= 0.5 and gd[0] <= 3.5 and (layout, src, dst) in CORNER_OK):
                    hits.append((a, b, gs, gd))
            assert len(hits) == 1, (layout, src, dst, hits)
            a, b, gs, gd = hits[0]
            if (layout, src, dst) not in CORNER_OK:
                assert gs[1] >= rx and gd[1] >= rx, (layout, src, dst, 'arrow meets a box corner', a, b)
            # and the head does not end nearer to another box than to its target
            for other, r in rects.items():
                if other != dst:
                    assert max(_dist_to_rect(b[0], b[1], r)) > 3.5, (layout, src, dst, 'ends at', other)
