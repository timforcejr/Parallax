"""rig: headless Chrome (CDP) smoke of the Drift Lens language-pair dropdown (EN/ZH, EN/ES, EN/HI). No Playwright.

    python src/demo_cdp_smoke_pairs.py --url http://127.0.0.1:PORT/ [--shots DIR] [--json OUT]

Per pair: switch the dropdown, go live, type an English sentence, press Auto-translate (the other side is
drafted by the local MT model, so no non-Latin text lives in this file), press Analyse, open a word panel;
checks the Hindi banner, the 3D card (zh/es/hi, hi live only), the 'unvalidated' caveats, no console errors and zero
requests off 127.0.0.1 (also enforced with a host-resolver rule). Typed text is never printed; only
pass/fail and counts are. --shots writes one PNG per pair (keep them outside the repo).
"""
import argparse
import base64
import json
import sys
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
import demo_cdp_smoke as base  # noqa: E402

EN = 'The old knight left the village at dawn.'
ESCAPED = "(()=>{const f=(id,v)=>{const e=document.getElementById(id);e.focus();e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));};%s;return true})()"
DONE = "(()=>{const r=document.getElementById('result');return r&&r.getAttribute('aria-busy')!=='true'&&r.querySelectorAll('.card').length>2})()"


def run_pair(cdp, lang, shots):
    c = {}
    cdp.ev("(()=>{const s=document.getElementById('pair');s.value=%s;s.dispatchEvent(new Event('change'));return true})()" % json.dumps(lang))
    cdp.pump(0.5)
    c['label'] = cdp.ev("document.getElementById('pair-label').textContent") == {'zh': 'EN / ZH', 'es': 'EN / ES', 'hi': 'EN / HI'}[lang]
    c['hi_banner'] = cdp.ev("!document.getElementById('hi-banner').hidden") == (lang == 'hi')
    c['curated_disabled'] = cdp.ev("document.querySelector('[data-mode=curated]').disabled") == (lang == 'hi')
    if lang != 'hi':
        cdp.ev("document.querySelector('[data-mode=curated]').click(); true")
        c['curated_renders'] = base.wait_for(cdp, DONE, 120)
    cdp.ev("document.querySelector('[data-mode=live]').click(); true")
    cdp.ev(ESCAPED % ("f('en',%s);f('zh','')" % json.dumps(EN)))
    cdp.ev("document.getElementById('mt-en').click(); true")
    c['mt_fills'] = base.wait_for(cdp, "document.getElementById('zh').value.length>0 && !document.getElementById('mt-en').disabled", 240)
    cdp.ev("document.getElementById('analyse').click(); true")
    c['analyse_renders'] = base.wait_for(cdp, DONE, 180)
    if c['analyse_renders']:
        base.wait_for(cdp, "document.querySelectorAll('#result .v3d').length>0", 60)
        txt = cdp.ev("document.getElementById('result').innerText")
        c['view3d_present'] = cdp.ev("document.querySelectorAll('#result .v3d canvas, #result .v3d table').length>0")   # es, hi (live)
        if lang != 'zh':
            if lang == 'hi':                      # the Hindi banner is repeated on the 3D card
                c['hi_banner_in_3d'] = bool(cdp.ev("!!document.querySelector('#result .v3d [data-caveat]')"))
            c['unvalidated_label'] = 'unvalidated' in txt
            c['swaps_not_available'] = 'not available for this pair' in txt
        cdp.ev("(()=>{const b=[...document.querySelectorAll('#result .ribbon')][1].querySelector('.word');if(b)b.click();return true})()")
        c['panel_opens'] = base.wait_for(cdp, "!document.getElementById('panel').hidden && !/Looking up/.test(document.getElementById('panel').innerText)", 60)
    if shots:
        cdp.pump(1)
        img = cdp.call('Page.captureScreenshot', format='png', captureBeyondViewport=True)['data']
        (Path(shots) / ('drift_lens_lang_%s.png' % lang)).write_bytes(base64.b64decode(img))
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
    tmp = base.tempfile.mkdtemp(prefix='cdp_pairs_')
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
        for lang in ('zh', 'es', 'hi'):
            out['pairs'][lang] = run_pair(cdp, lang, a.shots)
        out['back_to_zh_examples'] = bool(cdp.ev(
            "(()=>{const s=document.getElementById('pair');s.value='zh';s.dispatchEvent(new Event('change'));return document.querySelectorAll('#choice option').length===9})()"))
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
    out['pass'] = bool(out.get('page_loaded')) and all(all(v.values()) for v in out['pairs'].values()) and bool(out.get('back_to_zh_examples')) \
        and out.get('console_errors') == 0 and not out.get('non_loopback_hosts')
    print(json.dumps(out, indent=1))
    if a.json: a.json.write_text(json.dumps(out, indent=1) + '\n')
    return 0 if out['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
