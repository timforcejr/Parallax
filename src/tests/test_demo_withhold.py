"""whole-sentence slur screen: any token, segment or character overlapping a hit is withheld (counts only, no term is
ever printed or asserted as text). Non-Latin text is \\u-escaped. Runs in NLP and NLPctx (jieba parts skip without it)."""
import itertools
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import demo_explain as d
import static_lens as sl

NEUTRAL_PRE, NEUTRAL_SUF = '\u6211\u4eec', '\u56de\u5bb6\u4e86\u3002'
TERMS = {l: sl._screen()[l] for l in ('en', 'es', 'zh', 'hi')}


def fake_result(en, segs, pair='zh'):
    toks = list(d._EN_TOKEN.finditer(en)); tk = 'zh' if pair == 'zh' else 'tgt'
    tw = [j for j, s in enumerate(segs) if d._word(s)]
    sg = [{'word': m.group(), 'gain': 0.01 * (i + 1)} for i, m in enumerate(toks)]
    tg = [{'index': j, 'word': segs[j], 'gain': 0.02 * (n + 1) - 0.03} for n, j in enumerate(tw)]
    r = {'state': 'ok', 'input': {'en': en, tk + '_raw': ''.join(segs), tk + '_segments': list(segs), 'word_index': None},
         'normalised': {'en': en, tk: ''.join(segs)}, 'source': {'state': 'ok', 'gains': sg},
         'target': {'state': 'ok', 'gains': tg, 'top_index': tg[-1]['index']},
         'swaps': {'state': 'ok', 'basis': 'highest_gain', 'word_index': tw[1], 'candidates': [{'word': 'x', 'delta_cos': 0.1}]},
         'links': {'pairs': [{'source_index': i, 'target_index': j} for i, j in zip(range(len(toks)), tw)]}}
    if pair != 'zh':
        r['pair'] = pair
    return r


def run(en, segs, pair='zh'):
    es, ts = [tuple(p) for p in sl.screen_spans(en, 'en')], [tuple(p) for p in sl.screen_spans(''.join(segs), pair)]
    return d.withhold(fake_result(en, segs, pair), en, segs, es, ts), es, ts


def test_screen_spans_parity_and_shape():
    for lang, terms in TERMS.items():
        for t in terms:
            text = 'ok ' + t + ' ok' if lang in ('en', 'es') else NEUTRAL_PRE + t + NEUTRAL_SUF
            sp = sl.screen_spans(text, lang)
            assert len(sp) >= 1 and bool(sp) == sl.screened_text(text, lang)
        clean = 'river stone' if lang in ('en', 'es') else NEUTRAL_PRE + NEUTRAL_SUF
        assert sl.screen_spans(clean, lang) == [] and not sl.screened_text(clean, lang)
    with pytest.raises(ValueError):
        sl.screen_spans('a', 'fr')


def split_segments(t):
    return [NEUTRAL_PRE, t[:1], t[1:], NEUTRAL_SUF]          # a screened term split over two segments (jieba-like), neither holds it


def test_zh_split_term_withheld_in_words_view():
    n = 0
    for t in TERMS['zh']:
        segs = split_segments(t)
        assert not any(sl.screened(s, 'zh') for s in segs)       # the per-segment screen alone misses it
        res, es, ts = run('We went home late tonight', segs)
        assert ts and res['withheld']['target'] == 2 and res['withheld']['source'] == 0
        assert [g['index'] for g in res['target']['gains']] == [0, 3]
        assert all(p['target_index'] in (0, 3) for p in res['links']['pairs'])
        assert res['input']['zh_segments'].count(d.WITHHELD) == 2 and not any(sl.screened_text(v, 'zh') for v in res['input']['zh_segments'])
        assert not sl.screened_text(json.dumps(res, ensure_ascii=False), 'zh') and not sl.screened_text(res['normalised']['zh'], 'zh')
        assert res['swaps']['word_index'] is None and res['swaps']['candidates'] == []     # swap word 1 was withheld
        n += 1
    assert n == len(TERMS['zh'])


def test_en_hit_withholds_english_token_and_remaps_links():
    t = sorted(TERMS['en'])[0]
    segs = [NEUTRAL_PRE, '\u56de\u5bb6', '\u4e86']
    res, es, ts = run('river ' + t + ' stone', segs)
    assert es and not ts and res['withheld'] == {'source': 1, 'target': 0}
    assert [g['word'] for g in res['source']['gains']] == ['river', 'stone']
    assert not any(sl.screened_text(v, 'en') for v in [res['input']['en'], res['normalised']['en']] + [g['word'] for g in res['source']['gains']])
    assert [p['source_index'] for p in res['links']['pairs']] == [0, 1]       # old 0, 2 -> 0, 1; the link of old 1 is dropped
    assert len(res['links']['pairs']) == 2 and len(res['target']['gains']) == 3


@pytest.mark.parametrize('pair', ['es', 'hi'])
def test_es_hi_terms_withheld_including_normalisation_variants(pair):
    import unicodedata
    for t in TERMS[pair]:
        variants = [t]
        if pair == 'es':
            variants.append(unicodedata.normalize('NFD', t))
        else:
            variants.append(t[:2] + '\u200c' + t[2:])            # ZWNJ inside: the HImod path strips it
        for v in variants:
            segs = d.segment('uno ' + v + ' dos', pair)
            res, es, ts = run('one two three', segs, pair)
            assert ts and res['withheld']['target'] == 1 and not sl.screened_text(res['normalised']['tgt'], pair)
            assert len(res['target']['gains']) == len([s for s in segs if d._word(s)]) - 1


def test_no_hit_is_a_no_op_for_the_backend():
    ds = pytest.importorskip('demo_server')
    base = fake_result('river stone', ['\u6211\u4eec', '\u56de\u5bb6'])
    out = json.dumps(base, sort_keys=True)
    class W:
        def call(self, req):
            if req['op'] == 'segment': return ['\u6211\u4eec', '\u56de\u5bb6']
            if req['op'] == 'screen_spans': return sl.screen_spans(req['text'], req['lang'])
            return [False] * len(req['words'])
    b = ds.Backend(W(), lambda en, segs, word_index=None, zh_raw=None: json.loads(out), ValueError, withhold_fn=d.withhold)
    assert json.dumps(b.explain('river stone', '\u6211\u4eec\u56de\u5bb6', None), sort_keys=True) == json.dumps({**base, 'swaps': {**base['swaps'], 'dropped_screen': 0}}, sort_keys=True)


def test_backend_explain_withholds_split_term_and_swap_candidates():
    ds = pytest.importorskip('demo_server')
    t = TERMS['zh'][0]; segs = split_segments(t)
    clean = ['\u6211\u4eec', '\u56de\u5bb6', '\u4e86']
    class W:
        def call(self, req):
            if req['op'] == 'segment': return segs
            if req['op'] == 'screen_spans': return sl.screen_spans(req['text'], req['lang'])
            return [sl.screened(w, req['lang']) for w in req['words']]
    def fn(en, s, word_index=None, zh_raw=None):
        r = fake_result(en, s); r['swaps'].update(word_index=0, candidates=[{'word': t[:1], 'delta_cos': 0.1}, {'word': 'ok', 'delta_cos': 0.2}]); return r
    r = ds.Backend(W(), fn, ValueError, withhold_fn=d.withhold).explain('We went home late tonight', ''.join(segs), None)
    assert r['withheld']['target'] == 2 and len(r['target']['gains']) == 2
    # swap candidates: one that rebuilds a hit with its neighbour is dropped (counts only)
    class W3(W):
        def call(self, req):
            if req['op'] == 'segment': return ['\u6211', t[1:], NEUTRAL_SUF]
            return W.call(self, req)
    def fn3(en, s, word_index=None, zh_raw=None):
        r = fake_result(en, s); r['swaps'].update(word_index=0, candidates=[{'word': t[:1], 'delta_cos': 0.1}, {'word': 'ok', 'delta_cos': 0.2}]); return r
    r3 = ds.Backend(W3(), fn3, ValueError, withhold_fn=d.withhold).explain('We went home late', '\u6211' + t[1:] + NEUTRAL_SUF, None)
    assert len(r3['swaps']['candidates']) == 1 and r3['swaps']['dropped_screen'] == 1 and r3['swaps']['candidates'][0]['delta_cos'] == 0.2


def test_mt_output_split_term_refused_and_points_withheld():
    ds = pytest.importorskip('demo_server')
    t = TERMS['zh'][0]
    class MT:
        def call(self, req): return NEUTRAL_PRE + t[:1] + t[1:] + NEUTRAL_SUF
    class W:
        def call(self, req):
            if req['op'] == 'screen': return sl.screened_text(req['text'], req['lang'])
            if req['op'] == 'segment': return split_segments(t)
            if req['op'] == 'screen_spans': return sl.screen_spans(req['text'], req['lang'])
            raise AssertionError('no points call when screened')
    b = ds.Backend(W(), None, ValueError, mt=MT())
    with pytest.raises(ds.Refused) as e:
        b.translate('en', 'a')
    assert e.value.code == 'screened'
    with pytest.raises(ds.Refused) as e:
        b.points('river', NEUTRAL_PRE + t + NEUTRAL_SUF)
    assert (e.value.status, e.value.code) == (422, 'screened')


def test_real_jieba_split_counts():
    seg = pytest.importorskip('demo_segment')
    pytest.importorskip('jieba')
    pre = ['\u6211\u4eec', '\u4ed6', '\u4eca\u5929', '\u5979\u5728']; suf = ['\u56de\u5bb6', '\u4e86\u3002', '\u5f88\u591a\u4eba', '\u4ece\u6765\u4e0d\u8bf4']
    split = 0
    for t in TERMS['zh']:
        for p, s in itertools.product(pre, suf):
            segs = seg.segment(p + t + s)
            if sl.screened_text(''.join(segs), 'zh') and not any(sl.screened(x, 'zh') for x in segs):
                res, es, ts = run('We went home late', segs)
                assert res['withheld']['target'] >= 2 and not sl.screened_text(res['normalised']['zh'], 'zh')
                split += 1; break
    assert split >= 1
