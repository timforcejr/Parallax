"""rig: live /explain parity on the 9 committed examples vs demo/site/examples/*.json.

    python src/demo_live_parity.py --url http://127.0.0.1:PORT [--json OUT]

Every pre-existing field within 1e-5 except .target.top_index; top_index equals the committed
value on 01/02/03/05/07/08 and is null (state no_word_stands_out, committed max gain <= 0) on
04/06/09. Prints counts and field paths only. Stdlib only.
"""
import argparse
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

REPO = Path(__file__).resolve().parents[1]
NULL_TOP = ('04-literal', '06-faithful', '09-near-synonym-miss')


def diff(old, new, path=''):
    if isinstance(old, dict):
        if not isinstance(new, dict): return [path]
        return [p for k in old for p in (diff(old[k], new[k], path + '.' + k) if k in new else [path + '.' + k + ' (missing)'])]
    if isinstance(old, list):
        if not isinstance(new, list) or len(old) != len(new): return [path + ' (length)']
        return [p for i, (a, b) in enumerate(zip(old, new)) for p in diff(a, b, '%s[%d]' % (path, i))]
    if isinstance(old, float) and isinstance(new, float):
        return [] if abs(old - new) <= 1e-5 else [path]
    return [] if old == new and type(old) is type(new) else [path + ' (value)']


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args(argv)
    assert a.url.startswith('http://127.0.0.1:'), 'loopback only'
    res = {}
    for f in sorted((REPO / 'demo/site/examples').glob('[0-9][0-9]-*.json')):
        ex = json.loads(f.read_text(encoding='utf-8'))
        req = Request(a.url + '/explain', data=json.dumps({'en': ex['en'], 'zh': ex['zh']}).encode('utf-8'),
                      headers={'Content-Type': 'application/json', 'Origin': a.url})
        live = json.load(urlopen(req, timeout=120))
        old = ex['result']
        ds = [p for p in diff(old, live) if not p.startswith('.target.top_index')]
        old_top, new_top = old['target']['top_index'], live['target']['top_index']
        if f.stem in NULL_TOP:
            top_ok = new_top is None and live.get('state') == 'no_word_stands_out' and max(g['gain'] for g in old['target']['gains']) <= 0
        else:
            top_ok = new_top == old_top
        res[f.stem] = {'other_diffs': ds, 'top_index_ok': bool(top_ok), 'state': live.get('state')}
    out = {'examples': len(res), 'pass': len(res) == 9 and all(not v['other_diffs'] and v['top_index_ok'] for v in res.values()), 'per_example': res}
    print(json.dumps(out, indent=1))
    if a.json: a.json.write_text(json.dumps(out, indent=1) + '\n')
    return 0 if out['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
