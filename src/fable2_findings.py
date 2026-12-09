"""Fable 2: generate the findings cards from the shipped data (never hand-written claims).

    $NLP_PYTHON src/fable2_findings.py            # writes findings.json in every view of VIEWS

Reads baseline_{zh,hi}.json, examples_en_{zh,hi}.json (ranking) and feel_{zh,hi}.json from demo/designs/fable2/examples_view and
writes one JSON the page renders verbatim: three number cards plus, for the feel group, which rows fall inside / below / above the
faithful (intended-good) cosine range in each language and which row is lowest. Descriptive only, n = 5 per language.
src/tests/test_fable2_findings.py regenerates it and checks every claim against feel_*.json.
"""
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VIEW = ROOT / 'demo/designs/fable2/examples_view'
MAIN_VIEW = ROOT / 'demo/designs/main/examples_view'      # the merged Main design renders the same cards from its own copies
VIEWS = (VIEW, MAIN_VIEW)
PAIRS = (('zh', 'Chinese'), ('hi', 'Hindi'))


def f3(x): return '%.3f' % x


def feel_positions(feel):
    rows = sorted(feel['rows'], key=lambda r: r['cosine'])
    pos = {'inside': [], 'below': [], 'above': []}
    for r in rows:
        cp = r['cosine_position']
        key = 'below' if cp['below_good_min'] else 'above' if cp['above_good_max'] else 'inside'
        pos[key].append({'type': r['difference_type'], 'cosine': round(r['cosine'], 6)})
    return pos, rows[0]['difference_type'], rows[0]['cosine']


def bad_positions(ex, feel):
    """where each ranked off row sits against the faithful rows: below the faithful min, inside the faithful range
    [min, max], and above the faithful median (a subset of 'inside' unless above the max). Descriptive only; no threshold is tuned."""
    rk, g = ex['ranking'], feel['good_cosine']
    off = [e['cosine'] for e in ex['examples'] if e['label_intended'] != 'good']
    pos = {'below': sum(c < g['min'] for c in off), 'inside': sum(g['min'] <= c <= g['max'] for c in off),
           'above_median': sum(c > rk['median_good_cosine'] for c in off)}
    if pos['above_median'] != rk['n_bad_above_median_good'] or len(off) != rk['n_bad']:
        raise ValueError('off-row positions disagree with the ranking block: %r vs %r' % (pos, rk))
    return pos


NUM = {1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five'}


def removal(view, p, name, rk, short=False):
    """disclosure, generated from previous_run in the examples_en provenance sidecar: one neutral sentence with the overlap and
    off-pair mean before and after an editorial row removal, or None when the sidecar records no removal.
    short=True (Main): the same facts in two short sentences."""
    side = view / ('examples_en_%s.json.provenance.json' % p)
    prev = json.loads(side.read_text(encoding='utf-8')).get('previous_run') if side.is_file() else None
    if not prev or not prev.get('removed_cosines'): return None
    ids = sorted(prev['removed_cosines'])
    date = re.search(r'\d{4}-\d{2}-\d{2}', prev.get('note', ''))
    if short:
        return ('%s: %s off rows (%s) were removed by the team\'s editorial decision%s. With them, %d of %d off pairs sat above the '
                'faithful median (off mean %s); without, %d of %d (%s).' % (
                    name, NUM.get(len(ids), str(len(ids))), ', '.join(ids), ' on ' + date.group(0) if date else '',
                    prev['n_bad_above_median_good'], prev['n_bad'], f3(prev['mean_bad_cosine']),
                    rk['n_bad_above_median_good'], rk['n_bad'], f3(rk['mean_bad_cosine'])))
    return ('%s: %s off rows (%s) were removed by the team\'s editorial decision%s; with them %d of %d off pairs sat above the faithful '
            'median (off mean %s), without them %d of %d (off mean %s).' % (
                name, NUM.get(len(ids), str(len(ids))), ', '.join(ids), ' on ' + date.group(0) if date else '',
                prev['n_bad_above_median_good'], prev['n_bad'], f3(prev['mean_bad_cosine']),
                rk['n_bad_above_median_good'], rk['n_bad'], f3(rk['mean_bad_cosine'])))


def gap_words(q):
    """per-language wording of the faithful vs off mean gap, from the data (<=0.03 close, <=0.07 slightly)."""
    d = q['bad_mean'] - q['good_mean']
    a = abs(d)
    return ('close to the faithful ones' if a <= 0.03 else ('slightly ' if a <= 0.07 else '') + ('lower' if d < 0 else 'higher') + ' than the faithful ones') + \
        ' (mean %s vs %s)' % (f3(q['bad_mean']), f3(q['good_mean']))


def build(view=VIEW, short=None):
    """short (default: True for MAIN_VIEW only): Main wording, short sentences plus per-language bullet `points`."""
    if short is None: short = view == MAIN_VIEW
    data = {p: {k: json.loads((view / ('%s_%s.json' % (k, p))).read_text(encoding='utf-8')) for k in ('baseline', 'examples_en', 'feel')} for p, _ in PAIRS}
    out = {'source': 'src/fable2_findings.py from examples_view/{baseline,examples_en,feel}_{zh,hi}.json', 'pairs': {}, 'cards': []}
    rand, means, feel_txt, feel_nums = [], [], [], []
    all_clear = True
    for p, name in PAIRS:
        d = data[p]; b = d['baseline']['baseline']; real = d['baseline']['real']; rk = d['examples_en']['ranking']; F = d['feel']
        pos, low_t, low_c = feel_positions(F)
        all_clear &= real['frac_good_above_p95'] == 1.0 and real['frac_bad_above_p95'] == 1.0
        out['pairs'][p] = {'random_mean': b['mean'], 'random_p95': b['p95'], 'good_mean': rk['mean_good_cosine'], 'bad_mean': rk['mean_bad_cosine'],
                           'n_bad_above_median_good': rk['n_bad_above_median_good'], 'n_bad': rk['n_bad'],
                           'n_good': rk['n_good'], 'median_good': rk['median_good_cosine'],
                           'n_bad_below_good_min': bad_positions(d['examples_en'], F)['below'],
                           'n_bad_in_good_range': bad_positions(d['examples_en'], F)['inside'], 'removal': removal(view, p, name, rk, short),
                           'good_min': F['good_cosine']['min'], 'good_max': F['good_cosine']['max'], 'feel': pos, 'lowest': {'type': low_t, 'cosine': low_c}, 'n_feel': F['feel_cosine']['n']}
        rand.append('%s %s / %s' % (p, f3(b['mean']), f3(b['p95'])))
        means.append('%s %s vs %s' % (p, f3(rk['mean_good_cosine']), f3(rk['mean_bad_cosine'])))
        fmt = lambda L: ', '.join('%s (%s)' % (x['type'], f3(x['cosine'])) for x in L) or 'none'
        feel_txt.append('%s: inside the faithful range %s; below it %s%s; lowest %s (%s).' % (
            name, fmt(pos['inside']), fmt(pos['below']), ('; above it ' + fmt(pos['above'])) if pos['above'] else '', low_t, f3(low_c)))
        feel_nums.append('%s %d of %d inside' % (p, len(pos['inside']), F['feel_cosine']['n']))
    # group sizes differ per language after the zh bad-row removal; every count comes from the data
    n_pairs = ', '.join('%s %d' % (p, data[p]['examples_en']['ranking']['n_good'] + data[p]['examples_en']['ranking']['n_bad']) for p, _ in PAIRS)
    out['cards'] = [
        {'cls': 'f-good', 'verdict': 'clear', 'title': 'Related vs random',
         'text': 'A real translation sits far from a random pairing. ' + ('Every ranked pair in each language (%s) is above the random band.' % n_pairs if all_clear else 'Most pairs are above the random band.'),
         'nums': 'random mean / p95: ' + ', '.join(rand)},
        {'cls': 'f-bad', 'verdict': 'weak', 'title': 'Faithful vs subtly off',
         'text': 'Pairs that change the sense can still score high, and the ruler is not a judge of a translation. By language: ' + '; '.join(
             '%s %d of %d off pairs above the faithful median, off pairs score %s' % (p, out['pairs'][p]['n_bad_above_median_good'], out['pairs'][p]['n_bad'], gap_words(out['pairs'][p]))
             for p, _ in PAIRS) + '.' + ''.join(' ' + out['pairs'][p]['removal'] for p, _ in PAIRS if out['pairs'][p]['removal']),
         'nums': 'means, faithful vs off: ' + ', '.join(means)},
        {'cls': 'f-feel', 'verdict': 'partial', 'title': 'Same words, different feel',
         'text': ' '.join(feel_txt) + ' %s LLM-written rows per language, descriptive only;' % ', '.join(sorted({str(out['pairs'][p]['n_feel']) for p, _ in PAIRS})) + ' what a reader feels is not measured here.',
         'nums': 'different-feel rows inside the faithful range: ' + ', '.join(feel_nums)},
    ]
    if short:
        out['cards'] = short_cards(out, data)      # no generated About lines; Main's About page has no caveats
        out['legend'] = legend(out['cards'])       # one legend for the section, below the last card
    return out


# one legend under the last card instead of a key on every card. Meaning of each dot state per card; the
# legend lists only the states the strips use, one line per state, naming the cards where the meaning differs.
DOT_MEANING = {
    'f-good': {'in': 'above the grey band where almost all random pairs fall', 'out': 'inside that random band'},
    'f-bad': {'in': 'inside the range the faithful pairs span', 'above': 'inside the faithful range and above its middle score',
              'out': 'below the faithful range'},
    'f-feel': {'in': 'inside the range the faithful pairs span', 'above': 'above the faithful range', 'out': 'below the faithful range'},
}
CARD_NAME = {'f-good': 'first', 'f-bad': 'second', 'f-feel': 'third'}
DOT_WORD = (('in', 'Filled dot'), ('above', 'Ringed dot'), ('out', 'Hollow dot'))


def legend(cards):
    """[{'dot': state, 'text': line}] covering every dot state used by the strips of `cards`, in DOT_WORD order."""
    out = []
    for state, word in DOT_WORD:
        used = [c['cls'] for c in cards if any(state in row['dots'] for row in c.get('strip') or [])]
        if not used: continue
        groups = {}
        for cls in used: groups.setdefault(DOT_MEANING[cls][state], []).append(CARD_NAME[cls])
        if len(groups) == 1:
            text = '%s: %s.' % (word, next(iter(groups)))
        else:
            text = '%s: %s.' % (word, '; '.join('%s (%s card%s)' % (m, ' and '.join(n), 's' if len(n) > 1 else '') for m, n in groups.items()))
        out.append({'dot': state, 'text': text})
    return out


def short_cards(out, data):
    """rewritten by: Main's
    'What the ruler shows' cards. title and dot strip only (no body sentence, no per-card key); no verdict chip, bullets or nums line.
    Every number comes from the data; the branches (all_clear, one/both/neither language above the middle faithful score, same/
    different lowest feel type) follow the plan's section 2."""
    P = out['pairs']
    real = {p: data[p]['baseline']['real'] for p, _ in PAIRS}
    n_rank = {p: P[p]['n_good'] + P[p]['n_bad'] for p, _ in PAIRS}
    above = {p: round(real[p]['frac_good_above_p95'] * P[p]['n_good'] + real[p]['frac_bad_above_p95'] * P[p]['n_bad']) for p, _ in PAIRS}
    # the cards carry no body sentence (title, strips and count lines only); the three generated sentences
    # ("Every pair we ranked ...", "Subtly wrong translations ...", "Some feel changes ...") were removed, so 'text' is None.
    # one dot strip per language (data-generated): filled = above the random band / above the middle faithful score / inside
    # the faithful range
    strip_good = [{'label': name, 'dots': ['in'] * above[p] + ['out'] * (n_rank[p] - above[p]),
                   'count': '%d of %d above the random band' % (above[p], n_rank[p])} for p, name in PAIRS]
    # off-row strip, lowest first: hollow = below the faithful range, filled = inside it, ringed = above the middle faithful score
    strip_bad = [{'label': name, 'dots': ['out'] * P[p]['n_bad_below_good_min']
                  + ['in'] * (P[p]['n_bad'] - P[p]['n_bad_below_good_min'] - P[p]['n_bad_above_median_good'])
                  + ['above'] * P[p]['n_bad_above_median_good'],
                  'count': '%d of %d inside the faithful range \u00b7 %d above its middle \u00b7 off mean %s vs faithful mean %s' % (
                      P[p]['n_bad_in_good_range'], P[p]['n_bad'], P[p]['n_bad_above_median_good'], f3(P[p]['bad_mean']), f3(P[p]['good_mean']))}
                 for p, name in PAIRS]
    strip_feel = [{'label': name, 'dots': ['out'] * len(P[p]['feel']['below']) + ['in'] * len(P[p]['feel']['inside']) + ['above'] * len(P[p]['feel']['above']),
                   'count': '%d of %d within the faithful range' % (len(P[p]['feel']['inside']), P[p]['n_feel'])} for p, name in PAIRS]
    return [
        {'cls': 'f-good', 'verdict': None, 'title': 'Real translations stand out from random pairs', 'text': None,
         'points': [], 'nums': None,
         'strip': strip_good},
        {'cls': 'f-bad', 'verdict': None, 'title': 'Subtle mistakes: only weakly told apart', 'text': None,
         'points': [], 'nums': None,
         'strip': strip_bad},
        {'cls': 'f-feel', 'verdict': None, 'title': 'Changes in feel: some show, some hide', 'text': None,
         'points': [], 'nums': None,
         'strip': strip_feel},
    ]


def main():
    for view in VIEWS:
        out = build(view)
        (view / 'findings.json').write_text(json.dumps(out, indent=1, ensure_ascii=True) + '\n', encoding='utf-8')
        print('wrote', (view / 'findings.json').relative_to(ROOT))


if __name__ == '__main__': main()
