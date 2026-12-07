"""rig: headless Chrome (CDP) smoke test of the local Drift Lens page. No Playwright.

    python src/demo_cdp_smoke.py --url http://127.0.0.1:PORT/ [--chrome /usr/bin/google-chrome] [--json OUT]

Checks: (1) typed-pair round trip (live mode, an author-written example pair typed into the
boxes, result rendered); (2) no console errors / uncaught exceptions; (3) no horizontal scroll at
375 px; (4) zero non-127.0.0.1 requests (also enforced with a host-resolver rule). Typed text is
never printed or written; only pass/fail and counts are. Needs `websocket-client` (in NLP/NLPctx).
"""
import argparse
import json
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlparse
from urllib.request import urlopen

import websocket

REPO = Path(__file__).resolve().parents[1]
EXAMPLE = REPO / 'demo' / 'site' / 'examples' / '01-negation.json'


class CDP:
    def __init__(self, ws_url):
        self.ws = websocket.create_connection(ws_url, timeout=60, suppress_origin=True)
        self.n = 0
        self.events = []

    def call(self, method, **params):
        self.n += 1
        mid = self.n
        self.ws.send(json.dumps({'id': mid, 'method': method, 'params': params}))
        while True:
            m = json.loads(self.ws.recv())
            if m.get('id') == mid:
                if 'error' in m:
                    raise RuntimeError('%s: %s' % (method, m['error'].get('message')))
                return m.get('result', {})
            if 'method' in m:
                self.events.append(m)

    def pump(self, seconds):
        end = time.time() + seconds
        self.ws.settimeout(0.2)
        while time.time() < end:
            try:
                m = json.loads(self.ws.recv())
            except websocket.WebSocketTimeoutException:
                continue
            if 'method' in m:
                self.events.append(m)
        self.ws.settimeout(60)

    def ev(self, expr):
        r = self.call('Runtime.evaluate', expression=expr, returnByValue=True, awaitPromise=True)
        if 'exceptionDetails' in r:
            raise RuntimeError('eval failed')
        return r['result'].get('value')


def wait_for(cdp, expr, timeout=90):
    end = time.time() + timeout
    while time.time() < end:
        if cdp.ev(expr):
            return True
        cdp.pump(0.3)
    return False


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--url', required=True)
    ap.add_argument('--chrome', default=shutil.which('google-chrome') or shutil.which('chromium') or shutil.which('chromium-browser'))
    ap.add_argument('--json', type=Path)
    a = ap.parse_args(argv)
    if not a.chrome:
        print('NO_CHROME: no chrome/chromium installed', file=sys.stderr)
        return 3
    host = urlparse(a.url).hostname
    if host != '127.0.0.1':
        print('FATAL: url must be 127.0.0.1', file=sys.stderr)
        return 2
    ex = json.loads(EXAMPLE.read_text(encoding='utf-8'))
    tmp = tempfile.mkdtemp(prefix='cdp_smoke_')
    proc = subprocess.Popen([a.chrome, '--headless=new', '--disable-gpu', '--no-sandbox', '--remote-debugging-port=0',
                             '--remote-allow-origins=*', '--user-data-dir=' + tmp, '--no-first-run', '--disable-extensions',
                             '--disable-background-networking', '--disable-component-update', '--disable-sync',
                             '--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE 127.0.0.1', 'about:blank'],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    checks = {}
    try:
        port_file = Path(tmp) / 'DevToolsActivePort'
        for _ in range(100):
            if port_file.exists():
                break
            time.sleep(0.1)
        dport = port_file.read_text().split()[0]
        tabs = json.load(urlopen('http://127.0.0.1:%s/json' % dport))
        page = next(t for t in tabs if t['type'] == 'page')
        cdp = CDP(page['webSocketDebuggerUrl'])
        for d in ('Page', 'Runtime', 'Network', 'Log'):
            cdp.call(d + '.enable')
        cdp.call('Emulation.setDeviceMetricsOverride', width=375, height=800, deviceScaleFactor=1, mobile=True)
        cdp.call('Page.navigate', url=a.url)
        ok = wait_for(cdp, "document.readyState==='complete' && document.querySelectorAll('#choice option').length>0", 30)
        cdp.pump(1)
        checks['page_loaded'] = bool(ok)
        cdp.ev("document.querySelector('[data-mode=live]').click(); true")
        cdp.ev("(()=>{const f=(id,v)=>{const e=document.getElementById(id);e.focus();e.value=v;e.dispatchEvent(new Event('input',{bubbles:true}));};"
               "f('en',%s);f('zh',%s);document.getElementById('analyse').click();return true})()" % (json.dumps(ex['en']), json.dumps(ex['zh'])))
        rt = wait_for(cdp, "(()=>{const r=document.getElementById('result');return r&&r.getAttribute('aria-busy')!=='true'&&r.querySelectorAll('.card').length>0})()", 120)
        checks['typed_pair_round_trip'] = bool(rt)
        if rt:
            cdp.ev("(()=>{const b=document.querySelector('#result .word');if(b)b.click();return true})()")
            checks['word_panel_opens'] = bool(wait_for(cdp, "!document.getElementById('panel').hidden", 30))
        cdp.pump(1)
        for w in (375, 320):
            cdp.call('Emulation.setDeviceMetricsOverride', width=w, height=800, deviceScaleFactor=1, mobile=True)
            cdp.pump(0.5)
            sw = cdp.ev('document.documentElement.scrollWidth'); iw = cdp.ev('window.innerWidth')
            checks['no_hscroll_%dpx' % w] = sw <= iw
        errs = []
        urls = set()
        for e in cdp.events:
            m, p = e['method'], e['params']
            if m == 'Runtime.exceptionThrown':
                errs.append('exception')
            elif m == 'Runtime.consoleAPICalled' and p.get('type') == 'error':
                errs.append('console.error')
            elif m == 'Log.entryAdded' and p['entry'].get('level') == 'error':
                errs.append('log:' + p['entry'].get('source', ''))
            elif m == 'Network.requestWillBeSent':
                urls.add(urlparse(p['request']['url']))
        off = sorted({u.scheme + ':' + (u.hostname or '') for u in urls if u.scheme in ('http', 'https', 'ws', 'wss') and u.hostname != '127.0.0.1'})
        checks['no_console_errors'] = not errs
        checks['zero_non_loopback_requests'] = not off
        out = {'checks': checks, 'console_error_count': len(errs), 'console_error_kinds': sorted(set(errs)),
               'request_count': len(urls), 'non_loopback_hosts': off, 'chrome': a.chrome}
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
    out['pass'] = all(checks.values())
    print(json.dumps(out, indent=1))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1) + '\n')
    return 0 if out['pass'] else 1


if __name__ == '__main__':
    sys.exit(main())
