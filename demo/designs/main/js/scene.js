// the 3-D view under the sentence-reader card. Copied from demo/designs/fable2/js/scene.js and
// extended by Claude for the merged page: the reader drives it (show() for each selected pair, a stale mount is dropped if the reader
// has moved on), clear() for pairs that have no 3-D points (the contributed Hindi rows: nothing is drawn, the panel says so), and
// stage.dataset.shown names the pair on screen. One pair at a time: the words of both sentences, the two sentence markers and the
// stored nearest neighbours, placed by the chosen layout (PCA / autoencoder / t-SNE / UMAP coordinates shipped in
// examples_en_*.json for the 20 ranked pairs and feel3d_*.json for the 5 feel shifts). Drawn with js/langmap.js (shader, adapted
// from the XAI Project 2 demo under MIT). The word list beside the canvas is the same points: hovering or focusing a row lights the
// dot and its tooltip; picking a dot lights the row. The tooltip says word, language and the nearest partner in the other language
// IN THIS LAYOUT (a picture, not a score).
import {mountMap, webgl} from './langmap.js';

const el = (tag, text, cls) => { const e = document.createElement(tag); if (text != null) e.textContent = text; if (cls) e.className = cls; return e; };
const LANG = {zh: 'Chinese', hi: 'Hindi'};

function buildPoints(doc, ex, method) {
  const L = doc.layouts[method].coords, P = ex.pts, out = [];
  const push = (i, k) => {
    const p = doc.points[i], en = p.side === 'en', c = L[i];
    out.push({i, word: p.word, lang: en ? 'en' : 'tr', x: c[0], y: c[1], z: c[2],
      kind: k === 's' ? 'sent' : k === 'n' ? (en ? 'nbr-en' : 'nbr-other') : (en ? 'en' : 'other'), pair: false, partner: -1, far: false});
  };
  push(P.sent_en, 's'); push(P.sent_tr, 's');
  for (const i of P.words_en) push(i, 'w');
  for (const i of P.words_tr) push(i, 'w');
  for (const i of P.nbrs_en.concat(P.nbrs_tr)) push(i, 'n');
  // nearest point of the other language among this pair's own words, in the layout being shown
  const words = out.map((p, j) => [p, j]).filter(([p]) => p.kind === 'en' || p.kind === 'other');
  out.forEach(p => {
    let best = -1, bd = Infinity;
    for (const [q, j] of words) { if (q.lang === p.lang) continue; const d = Math.hypot(q.x - p.x, q.y - p.y, q.z - p.z); if (d < bd) { bd = d; best = j; } }
    p.near = best;
  });
  return out;
}

export function mountScene(stage, wordsEl, ctl) {
  let ctrl = null, cur = null, pts = [], rows = [], pair = 'zh', gl = webgl(), ticket = 0;
  const canvas = stage.querySelector('canvas'), overlay = stage.querySelector('.overlay');
  // the notes that stand in for the view (no WebGL, no points) live in the collapsed word list; open it for them, close it again after.
  const det = wordsEl.closest('details');
  let autoOpen = false;
  const needList = on => { if (!det) return; if (on && !det.open) { det.open = true; autoOpen = true; } else if (!on && autoOpen) { det.open = false; autoOpen = false; } };
  if (!gl) { ctl.nogl.hidden = false; canvas.hidden = true; overlay.hidden = true; needList(true); }

  const label = i => { const p = pts[i]; return p.kind === 'sent' ? (p.lang === 'en' ? 'English' : LANG[pair]) + ' sentence' : (p.kind.startsWith('nbr') ? '~' : '') + p.word; };
  const kindName = p => (p.kind === 'sent' ? 'sentence marker' : p.kind.startsWith('nbr') ? 'nearby word' : 'word in the sentence');
  const describe = i => {
    const p = pts[i], bits = [p.lang === 'en' ? 'English' : LANG[pair], kindName(p)];
    if (p.near >= 0) bits.push('nearest ' + (p.lang === 'en' ? LANG[pair] : 'English') + ' word in this layout: ' + pts[p.near].word);
    return bits.join(' · ');
  };
  function lightRow(i) { rows.forEach((r, j) => r.classList.toggle('on', j === i)); if (i >= 0 && rows[i]) rows[i].scrollIntoView({block: 'nearest'}); }

  function drawRows() {
    wordsEl.replaceChildren();
    const head = el('div', null, 'wl-head');
    head.append(el('span', 'English', 'lkey k-en'), el('span', LANG[pair], 'lkey k-tr'), el('span', 'sentence marker', 'lkey k-sent'));
    const tbl = el('table'), tb = el('tbody'), th = el('thead'), hr = el('tr');
    for (const t of ['Point', 'Language', 'Nearest partner']) { const c = el('th', t); c.scope = 'col'; hr.append(c); }
    th.append(hr);
    const cap = el('caption', 'Points in this view: hover or focus a row to find its dot.', 'muted wl-cap');
    tbl.append(cap, th, tb);
    rows = pts.map((p, i) => {
      const tr = el('tr', null, p.kind.startsWith('nbr') ? 'nbr' : '');
      const td = el('td'), b = el('button'); b.type = 'button';
      const sw = el('span', null, 'sw ' + (p.kind === 'sent' ? 'sent' : p.lang === 'en' ? 'en' : 'tr'));
      const word = el('span', label(i)); if (p.kind !== 'sent') word.lang = p.lang === 'en' ? 'en' : pair;
      b.append(sw, word); b.setAttribute('aria-label', label(i) + '. ' + describe(i));
      td.append(b);
      const partner = el('td', p.near >= 0 ? pts[p.near].word : ''); if (p.near >= 0) partner.lang = p.lang === 'en' ? pair : 'en';
      tr.append(td, el('td', p.lang === 'en' ? 'English' : LANG[pair]), partner);
      const go = () => { if (ctrl) ctrl.focus(i); lightRow(i); };
      b.addEventListener('pointerenter', go); b.addEventListener('focus', go); b.addEventListener('click', go);
      tb.append(tr); return tr;
    });
    wordsEl.append(head, tbl);
  }

  const onFocus = i => lightRow(i);
  const onRotate = on => ctl.rotate.setAttribute('aria-pressed', String(on));
  ctl.rotate.addEventListener('click', () => { if (!ctrl) return; const on = ctl.rotate.getAttribute('aria-pressed') !== 'true'; onRotate(ctrl.rotate(on)); });
  ctl.labels.addEventListener('click', () => { if (!ctrl) return; const on = ctl.labels.getAttribute('aria-pressed') !== 'true'; ctl.labels.setAttribute('aria-pressed', String(on)); ctrl.labels(on); });
  ctl.reset.addEventListener('click', () => { if (ctrl) ctrl.reset(); lightRow(-1); });
  // Navigation is the familiar OrbitControls set from langmap.js (drag to orbit with grab cursor and damping, wheel zoom once the view
  // is engaged, right- or shift-drag pan, touch drag and pinch, arrow keys); a double-click returns to the home view.
  canvas.addEventListener('dblclick', () => { if (ctrl) ctrl.reset(); lightRow(-1); });

  function drop() { if (ctrl) { ctrl.dispose(); ctrl = null; } cur = null; }
  function setEmpty(msg) {
    ctl.empty.textContent = msg || ''; ctl.empty.hidden = !msg;
    if (gl) { canvas.hidden = !!msg; overlay.hidden = !!msg; }
    stage.classList.toggle('empty', !!msg);
  }

  return {
    async show(doc, ex, method, p) {
      const mine = ++ticket;
      pair = p;
      if (gl) needList(false);
      const same = cur && cur.id === ex.id && cur.pair === p && cur.doc === doc;
      pts = buildPoints(doc, ex, method);
      drawRows(); setEmpty('');
      stage.dataset.shown = ex.id; stage.dataset.layout = method;
      if (!gl) return;
      if (same && ctrl) { ctrl.morph(pts); return; }
      drop();
      cur = {id: ex.id, pair: p, doc};
      try {
        const c = await mountMap(stage, pts, {label, describe, onFocus, onRotate, kind: i => pts[i].kind, tagClass: i => (pts[i].kind.startsWith('nbr') ? 'nbr' : ''), labelsOf: 'words', home: [0.9, 0.55, 1.9]});
        if (mine !== ticket) { c.dispose(); return; }              // the reader moved on while three.js loaded: keep only the newest mount
        ctrl = c;
        onRotate(ctrl.rotating()); ctl.rotate.disabled = ctrl.reduced;
      } catch (e) { if (mine === ticket) { gl = false; ctl.nogl.hidden = false; canvas.hidden = true; stage.dataset.glFail = '1'; needList(true); } }
    },
    clear(msg, note) {                                // a pair with no 3-D points: draw nothing and say so
      ++ticket; drop(); pts = []; rows = [];
      stage.dataset.shown = ''; setEmpty(msg);
      wordsEl.replaceChildren(el('p', note || msg, 'muted wl-empty')); needList(true);
    },
  };
}
