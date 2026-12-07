// Live model switch (header) and the "Score your own pair" slot. OFF on every page load, never auto-loads (even when cached).
// ON: device check, then the notice with a confirm click, then a Web Worker (js/scorer_worker.js) fetches the model from the same-origin
// base (data-scorer-base, default ./scorer/) with a progress bar; OFF terminates the worker, which frees the model and its WASM heap.
// Reference lines for a scored pair come from the page's own examples_view JSON (random-pair mean/p95, faithful median), never constants.
// Typed text is never stored (no localStorage, no form submission, autocomplete and spellcheck off), never logged and never leaves the
// tab: it goes to the worker by postMessage only. All text goes through textContent.
import {NOTICE, initial, reduce, deviceVerdict, failKind, placement, resolveBase, gtHref} from './live_state.js';

const $ = s => document.querySelector(s);
const sw = $('#live-switch'), panel = $('#live-panel'), notice = $('#live-notice'), msg = $('#live-msg');
const bar = $('#live-progress'), barEl = bar.querySelector('progress'), barText = $('#live-progress-text');
const onRow = $('#live-on'), slot = $('#own');
const enIn = $('#own-en'), trIn = $('#own-tr'), scoreBtn = $('#own-score'), out = $('#own-out'), slotState = $('#own-state');
const gt = $('#own-gt-link');     // Google Translate link (new tab, language pair only, never the typed text)
const LANG = {zh: 'Chinese', hi: 'Hindi'};
const f3 = x => x.toFixed(3);

let st = initial(), worker = null, seq = 0, base = null, files = {}, ownLang = 'zh', fidelity = null;
const refs = {};

function setSwitch() {
  sw.setAttribute('aria-checked', String(st.state === 'on' || st.state === 'loading'));
  sw.dataset.state = st.state;
  $('#live-switch-state').textContent = {off: 'off', confirm: 'off', loading: 'loading', on: 'on'}[st.state];
}

function dispatch(ev) {
  st = reduce(st, ev);
  for (const fx of st.effects) EFFECTS[fx]();
  msg.textContent = st.message || '';
  msg.hidden = !st.message;
  onRow.hidden = st.state !== 'on';
  bar.hidden = st.state !== 'loading';
  setSwitch();
}

const EFFECTS = {
  'show-panel': () => { panel.hidden = false; },
  'hide-panel': () => { panel.hidden = true; },
  'show-notice': () => { notice.hidden = false; $('#live-confirm').focus(); },
  'hide-notice': () => { notice.hidden = true; },
  'start-worker': startWorker,
  'stop-worker': stopWorker,
  'enable-slot': () => enableSlot(true),
  'disable-slot': () => enableSlot(false),
};

function startWorker() {
  files = {}; barEl.value = 0; barText.textContent = 'Starting';
  base = resolveBase(sw.dataset.scorerBase, location.href);
  if (!base) { queueMicrotask(() => dispatch({type: 'fail', kind: 'missing'})); return; }
  try { worker = new Worker(new URL('./scorer_worker.js', import.meta.url), {type: 'module'}); }
  catch (e) { queueMicrotask(() => dispatch({type: 'fail', kind: 'other'})); return; }
  const w = worker;
  w.onmessage = ev => { if (w === worker) onWorker(ev.data || {}); };
  w.onerror = ev => { ev.preventDefault(); if (w === worker) dispatch({type: 'fail', kind: failKind(ev.message)}); };
  w.postMessage({type: 'load', base});
}

function stopWorker() {
  if (worker) { worker.onmessage = worker.onerror = null; worker.terminate(); }
  worker = null; files = {};
  scoreBtn.removeAttribute('aria-busy');
}

function onWorker(m) {
  if (m.type === 'progress') {
    files[m.file] = [m.loaded || 0, m.total || 0];
    let a = 0, b = 0; for (const [l, t] of Object.values(files)) { a += l; b += t; }
    if (b) { barEl.value = Math.min(100, 100 * a / b); barText.textContent = 'Loading the model: ' + Math.round(a / 1e6) + ' of ' + Math.round(b / 1e6) + ' MB'; }
  } else if (m.type === 'starting') { barEl.removeAttribute('value'); barText.textContent = 'Starting the model in this tab'; }
  else if (m.type === 'ready') { dispatch({type: 'ready'}); loadFidelity(); }
  else if (m.type === 'scored') showScore(m);
  else if (m.type === 'fail') dispatch({type: 'fail', kind: m.kind || failKind(m.message, m.name)});
}

sw.addEventListener('click', () => {
  const device = deviceVerdict({deviceMemory: navigator.deviceMemory, ua: navigator.userAgent,
    coarse: matchMedia('(pointer: coarse)').matches, width: innerWidth});
  dispatch({type: 'toggle', device});
});
$('#live-confirm').addEventListener('click', () => dispatch({type: 'confirm'}));
$('#live-cancel').addEventListener('click', () => { dispatch({type: 'cancel'}); sw.focus(); });
$('#live-dismiss').addEventListener('click', () => { if (st.state === 'confirm') dispatch({type: 'cancel'}); panel.hidden = true; msg.hidden = true; sw.focus(); });
$('#live-forget').addEventListener('click', async () => {
  try { if (typeof caches !== 'undefined') await caches.delete('transformers-cache'); $('#live-forget-done').hidden = false; }
  catch (e) { /* nothing cached */ }
});
notice.querySelector('p').textContent = NOTICE;

// ---------- the slot ----------
function enableSlot(on) {
  for (const x of [enIn, trIn, scoreBtn]) { x.disabled = !on; x.setAttribute('aria-disabled', String(!on)); }
  slot.classList.toggle('live', on);
  slotState.textContent = on ? '(live model on)' : '(turn on Live model)';
  if (!on) { out.hidden = true; out.replaceChildren(); }
}
for (const b of document.querySelectorAll('#own-lang button')) b.addEventListener('click', () => {
  ownLang = b.dataset.lang;
  for (const o of document.querySelectorAll('#own-lang button')) o.setAttribute('aria-pressed', String(o === b));
  trIn.lang = ownLang; $('#own-tr-name').textContent = LANG[ownLang];
  out.hidden = true; out.replaceChildren();
  if (gt) gt.href = gtHref(gt.href, ownLang);
});

async function loadRefs(lang) {
  if (refs[lang]) return refs[lang];
  const get = async rel => { const r = await fetch(rel); if (!r.ok) throw new Error('load ' + rel); return r.json(); };
  const [base_, doc] = await Promise.all([get('examples_view/baseline_' + lang + '.json'), get('examples_view/examples_en_' + lang + '.json')]);
  return (refs[lang] = {mean: base_.baseline.mean, p95: base_.baseline.p95, n: base_.baseline.n, median: doc.ranking.median_good_cosine,
    nGood: doc.ranking.n_good});
}
async function loadFidelity() {
  try { const r = await fetch(base + 'fidelity.json'); if (r.ok) fidelity = await r.json(); } catch (e) { fidelity = null; }
  $('#own-fidelity').textContent = fidelityNote();
}
function fidelityNote() {
  const s = fidelity && fidelity.summary;
  const tail = s ? 'by up to ' + s.max_abs_delta.toFixed(4) + ' (mean ' + s.mean_abs_delta.toFixed(4) + ', ' + s.n_pairs + ' reference pairs, fidelity check)'
    : 'by up to about 0.004 (fidelity check)';
  const h = fidelity && fidelity.hi_off_above_faithful_median;
  const shift = h ? ' Under the live model the Hindi count of off pairs above the faithful median is ' + h.live + ' instead of ' + h.offline + '; the page keeps the offline numbers.' : '';
  return 'Live model: a pruned LaBSE with int8 weights. Its cosines differ from the offline LaBSE ' + tail + '.' + shift;
}

scoreBtn.addEventListener('click', () => {
  if (st.state !== 'on' || !worker || scoreBtn.getAttribute('aria-busy') === 'true') return;
  const en = enIn.value.trim(), tr = trIn.value.trim();
  if (!en || !tr) { out.hidden = false; out.replaceChildren(para('Type an English sentence and its ' + LANG[ownLang] + ' translation first.', 'muted')); return; }
  scoreBtn.setAttribute('aria-busy', 'true'); scoreBtn.textContent = 'Scoring';
  worker.postMessage({type: 'score', id: ++seq, en, tr});
});

function para(text, cls) { const p = document.createElement('p'); p.textContent = text; if (cls) p.className = cls; return p; }
const SVG = 'http://www.w3.org/2000/svg';
const sv = (tag, attrs) => { const e = document.createElementNS(SVG, tag); for (const k in attrs) e.setAttribute(k, attrs[k]); return e; };

async function showScore(m) {
  scoreBtn.removeAttribute('aria-busy'); scoreBtn.textContent = 'Score';
  if (m.id !== seq) return;
  const lang = ownLang;
  let r;
  try { r = await loadRefs(lang); } catch (e) { r = null; }
  out.replaceChildren();
  const head = document.createElement('p'); head.className = 'own-cos';
  head.append('LaBSE cosine ', Object.assign(document.createElement('b'), {textContent: f3(m.cos)}));
  out.append(head);
  if (r) {
    const W = 600, x = c => 12 + Math.max(0, Math.min(1, c)) * (W - 24);
    const svg = sv('svg', {viewBox: '0 0 ' + W + ' 54', class: 'own-bar', role: 'img',
      'aria-label': 'Your pair at ' + f3(m.cos) + ' on a 0 to 1 line; random pairs mean ' + f3(r.mean) + ', 95% below ' + f3(r.p95) + '; faithful median ' + f3(r.median) + '.'});
    svg.append(sv('rect', {class: 'own-band', x: 12, y: 14, width: x(r.p95) - 12, height: 18, rx: 4}),
      sv('line', {class: 'axis', x1: 12, x2: W - 12, y1: 32, y2: 32}),
      sv('line', {class: 'own-mean', x1: x(r.mean), x2: x(r.mean), y1: 14, y2: 32}),
      sv('line', {class: 'band-edge', x1: x(r.p95), x2: x(r.p95), y1: 10, y2: 32}),
      sv('line', {class: 'median', x1: x(r.median), x2: x(r.median), y1: 10, y2: 32}),
      sv('circle', {class: 'own-dot', cx: x(m.cos), cy: 23, r: 7}));
    for (const t of [0, 0.5, 1]) { const tl = sv('text', {class: 'tlabel', x: x(t), y: 48, 'text-anchor': t === 0 ? 'start' : t === 1 ? 'end' : 'middle'}); tl.textContent = t.toFixed(1); svg.append(tl); }
    out.append(svg);
    const keys = document.createElement('ul'); keys.className = 'own-keys';
    for (const [cls, text] of [['k-you', 'your pair ' + f3(m.cos)], ['k-rand', 'random pairs: mean ' + f3(r.mean) + ', 95% below ' + f3(r.p95) + ' (n=' + r.n + ')'],
      ['k-med', 'faithful median ' + f3(r.median) + ' (n=' + r.nGood + ')']]) { const li = document.createElement('li'); li.className = cls; li.textContent = text; keys.append(li); }
    out.append(keys);
    out.append(para('Your pair sits ' + placement(m.cos, r.p95, r.median) + '.'));
    const notes = document.createElement('ul'); notes.className = 'caveat pts';
    // review notes are in About
    for (const t of ['Reference lines: this page\'s ranked ' + LANG[lang] + ' examples, not your pair.']) { const li = document.createElement('li'); li.textContent = t; notes.append(li); }
    out.append(notes);
  } else out.append(para('The reference lines did not load; the cosine above stands alone.', 'muted'));
  out.hidden = false;
}

enableSlot(false);
setSwitch();
