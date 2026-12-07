"""rig: headless Chrome (CDP) smoke of the Drift Lens zh Words / Characters toggle. No Playwright.

    python src/demo_cdp_smoke_chars.py --url http://127.0.0.1:PORT/ [--shots DIR] [--json OUT]

On one curated and one live zh pair: toggle to Characters (ribbons, curves, no percentile, 'unvalidated' label, the 3D card and
swaps stay), click a character (opens its word's panel), toggle back to Words and require the DOM of the three leading cards to be
identical to the first Words render; zero non-127.0.0.1 requests (also enforced by a host-resolver rule), no console errors.
Chinese text is read from the committed example JSON at run time (this file is ASCII); typed text is never printed.
"""
import argparse
import base64
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_cdp_smoke as base  # noqa: E402

EXAMPLE = base.REPO / 'demo' / 'site' / 'examples' / '01-negation.json'
DONE = "(()=>{const r=document.getElementById('result');return r&&r.getAttribute('aria-busy')!=='true'&&r.querySelectorAll('.card').length>2})()"
UNIT = "document.querySelector('#result .unit-view')"
CHARS_ON = "(()=>{const u=%s;return !!u&&u.querySelector('[data-units=chars]').getAttribute('aria-pressed')==='true'&&!!u.querySelector('.charword')})()" % UNIT


def check_pair(cdp, name, shot):
    c = {}
    c['toggle_present_words_default'] = bool(cdp.ev("(()=>{const u=%s;return !!u&&u.querySelector('[data-units=words]').getAttribute('aria-pressed')==='true'&&u.querySelector('[data-units=chars]').getAttribute('aria-pressed')==='false'})()" % UNIT))
    words_html = cdp.ev(UNIT + '.innerHTML')
    n_words = cdp.ev("[...%s.querySelectorAll('.ribbon')][1].querySelectorAll('button').length" % UNIT)
    cards_before = cdp.ev("document.querySelectorAll('#result > .card, #result > .unit-view > .card').length")
    cdp.ev("%s.querySelector('[data-units=chars]').click(); true" % UNIT)
    c['chars_render'] = base.wait_for(cdp, CHARS_ON, 120)
    if c['chars_render']:
        txt = cdp.ev(UNIT + '.innerText')
        c['chars_more_than_words'] = cdp.ev("[...%s.querySelectorAll('.ribbon')][1].querySelectorAll('button').length" % UNIT) > n_words
        c['unvalidated_label'] = 'Unvalidated (character view; validation was word-level)' in txt
        c['no_percentile_value'] = cdp.ev("[...%s.querySelectorAll('.scores .muted')].every(e=>e.textContent!=='Percentile')" % UNIT) and '%' not in cdp.ev("%s.querySelector('.scores').innerText" % UNIT)
        c['word_level_note'] = 'swaps stay word-level' in txt
        c['curves_drawn'] = bool(cdp.ev("%s.querySelectorAll('svg path.curve').length>0" % UNIT))
        c['other_cards_kept'] = cdp.ev("document.querySelectorAll('#result > .card').length") >= 2
        cdp.ev("%s.querySelector('.charword button').click(); true" % UNIT)
        c['char_click_opens_word_panel'] = base.wait_for(cdp, "!document.getElementById('panel').hidden", 30)
        if shot:
            cdp.pump(1)
            cdp.ev("%s.scrollIntoView(); true" % UNIT)
            img = cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)['data']
            (Path(shot) / ('drift_lens_chars_%s.png' % name)).write_bytes(base64.b64decode(img))
    cdp.ev("%s.querySelector('[data-units=words]').click(); true" % UNIT)
    c['back_to_words_identical'] = base.wait_for(cdp, "%s.innerHTML===%s" % (UNIT, json.dumps(words_html)), 30)
    c['cards_before_after'] = cards_before == cdp.ev("document.querySelectorAll('#result > .card, #result > .unit-view > .card').length")
    return c


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--chrome', default=base.shutil.which('google-chrome') or base.shutil.which('chromium'))
    ap.add_argument('--shots', type=Path)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args(argv)
    if urlparse(a.url).hostname != '127.0.0.1':
        print('FATAL: url must be 127.0.0.1', file=sys.stderr); return 2
    ex = json.loads(EXAMPLE.read_text(encoding='utf-8'))
    tmp = base.tempfile.mkdtemp(prefix='cdp_chars_')
    proc = base.subprocess.Popen([a.chrome, '--headless=new', '--disable-gpu', '--no-sandbox', '--remote-debugging-port=0',
                                  '--remote-allow-origins=*', '--user-data-dir=' + tmp, '--no-first-run', '--disable-extensions',
                                  '--disable-background-networking', '--disable-component-update', '--disable-sync',
                                  '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1', 'about:blank'],
                                 stdout=base.subprocess.DEVNULL, stderr=base.subprocess.DEVNULL)
    out = {'pairs': {}}
    try:
        port_file = Path(tmp) / 'DevToolsActivePort'
        for _ in range(100):
            if port_file.exists(): break
            base.time.sleep(0.1)
        dport = port_file.read_text().split()[0]
        page = next(t for t in json.load(base.urlopen('http://127.0.0.1:%s/json' % dport)) if t['type'] == 'page')
        cdp = base.CDP(page['webSocketDebuggerUrl'])
        for d in ('Page', 'Runtime', 'Network', 'Log'):
            cdp.call(d + '.enable')
        cdp.call('Emulation.setDeviceMetricsOverride', width=1100, height=1400, deviceScaleFactor=1, mobile=False)
        cdp.call('Page.navigate', url=a.url)
        out['page_loaded'] = base.wait_for(cdp, "document.readyState==='complete' && document.querySelectorAll('#choice option').length>0", 30)
        out['curated_renders'] = base.wait_for(cdp, DONE, 120)
        out['pairs']['curated'] = check_pair(cdp, 'curated', a.shots)
        cdp.ev("document.querySelector('[data-mode=live]').click(); true")
        cdp.ev("(()=>{const f=(id,v)=>{const e=document.getElementById(id);e.focus();e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));};"
               "f('en',%s);f('zh',%s);document.getElementById('analyse').click();return true})()" % (json.dumps(ex['en']), json.dumps(ex['zh'])))
        out['live_renders'] = base.wait_for(cdp, DONE, 180)
        out['pairs']['live'] = check_pair(cdp, 'live', a.shots)
        cdp.pump(1)
        errs, urls = [], set()
        for e in cdp.events:
            m, p = e['method'], e['params']
            if m == 'Runtime.exceptionThrown': errs.append('exception')
            elif m == 'Runtime.consoleAPICalled' and p.get('type') == 'error': errs.append('console.error')
            elif m == 'Log.entryAdded' and p['entry'].get('level') == 'error': errs.append('log:' + p['entry'].get('source', ''))
            elif m == 'Network.requestWillBeSent': urls.add(urlparse(p['request']['url']))
        off = sorted({u.scheme + ':' + (u.hostname or '') for u in urls if u.scheme in ('http', 'https', 'ws', 'wss') and u.hostname != '127.0.0.1'})
        out.update(console_errors=len(errs), console_error_kinds=sorted(set(errs)), request_count=len(urls), non_loopback_hosts=off)
    finally:
        proc.terminate()
        try: proc.wait(10)
        except base.subprocess.TimeoutExpired: proc.kill()
        base.shutil.rmtree(tmp, ignore_errors=True)
    out['pass'] = bool(out.get('page_loaded')) and bool(out.get('curated_renders')) and bool(out.get('live_renders')) \
        and all(all(v.values()) for v in out['pairs'].values()) and out.get('console_errors') == 0 and not out.get('non_loopback_hosts')
    print(json.dumps(out, indent=1))
    if a.json: a.json.write_text(json.dumps(out, indent=1) + '\n')
    return 0 if out['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
