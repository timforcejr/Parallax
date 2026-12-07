// copied from demo/designs/fable2/js/langmap.js; changes: wheel guard (no page
// scroll trap), maxDistance 5, per-mount listeners removed on dispose. Original header follows.
// the Languages map. One THREE.Points cloud drawn with a soft round-point shader (shape by language, outliers as
// diamonds), a glow sprite on the focused or hovered point, muted held-out pair lines and index-only labels. The point shader,
// glow sprite and picking are adapted from the XAI Project 2 demo (web/js/view3d.js; MIT, same author;
// copyright holder named in the page footer tagline); colours come from the page's CSS tokens. Frozen PCA3 coordinates only: points carry a rank number, never a word.
let lib = null;
async function three() {
  if (!lib) {
    const THREE = await import('../vendor/three/three.module.js');
    const {OrbitControls} = await import('../vendor/three/OrbitControls.js');
    lib = {THREE, OrbitControls};
  }
  return lib;
}

export const SHAPE = {en: 0, other: 1, outlier: 3};    // circle / square / diamond (index into FRAG)
const BASE = 0.05, BIG = 0.1;

const VERT = `
attribute float aSize; attribute float aAlpha; attribute float aShape;
varying vec3 vColor; varying float vAlpha; varying float vShape;
uniform float uScale; uniform float uPx;
void main() {
  vColor = color; vAlpha = aAlpha; vShape = aShape;
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_PointSize = clamp(aSize * uScale / -mv.z, 2.0, 34.0) * uPx;
  gl_Position = projectionMatrix * mv;
}`;
const FRAG = `
varying vec3 vColor; varying float vAlpha; varying float vShape;
void main() {
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float d;
  if (vShape < 0.5) d = length(p);
  else if (vShape < 1.5) d = max(abs(p.x), abs(p.y)) * 1.12;
  else if (vShape < 2.5) d = max(abs(p.x) * 0.95 - p.y * 0.55, p.y) * 1.25 + 0.12;
  else d = (abs(p.x) + abs(p.y)) * 0.92;
  float a = 1.0 - smoothstep(0.78, 1.0, d);
  if (a < 0.02 || vAlpha < 0.01) discard;
  gl_FragColor = vec4(vColor, a * vAlpha);
}`;

function glowTexture(THREE) {
  const c = document.createElement('canvas'); c.width = c.height = 128;
  const g = c.getContext('2d'), grad = g.createRadialGradient(64, 64, 0, 64, 64, 64);
  grad.addColorStop(0, 'rgba(255,255,255,1)'); grad.addColorStop(0.25, 'rgba(255,255,255,0.45)'); grad.addColorStop(1, 'rgba(255,255,255,0)');
  g.fillStyle = grad; g.fillRect(0, 0, 128, 128);
  return new THREE.CanvasTexture(c);
}

export function webgl() {
  try {
    const probe = document.createElement('canvas');     // detect first so three.js never logs a failed context
    return !!(probe.getContext('webgl2') || probe.getContext('webgl'));
  } catch (e) { return false; }
}

const shapeOf = p => (p.far ? SHAPE.outlier : p.lang === 'en' ? SHAPE.en : SHAPE.other);

// stage: a box holding <canvas>, .lmap-labels and .lmap-tip. points: [{lang, x, y, z, pair, partner, far, ...}].
// o: {label(i), describe(i), onFocus(i), onRotate(on)}. Returns a controller, or throws if WebGL fails.
// optional per-point styling for the Examples view: o.kind(i) -> 'en' | 'other' | 'sent' | 'nbr-en' | 'nbr-other'
// (colour and size), o.tagClass(i) -> extra label class, o.labelsOf -> 'all' | 'words' (default: Labels button shows all),
// o.home -> camera home position; controller.morph(points) animates to new coordinates (same point count, XAI setCloud idea).
export async function mountMap(stage, points, o) {
  const {THREE, OrbitControls} = await three();
  const canvas = stage.querySelector('canvas'), layer = stage.querySelector('.lmap-labels'), tip = stage.querySelector('.lmap-tip');
  // listeners on the shared stage/canvas are tied to this mount and removed by dispose() (the next pair remounts on the same canvas)
  const ac = new AbortController(), on = (t, type, fn, opt) => t.addEventListener(type, fn, Object.assign({signal: ac.signal}, opt || {}));
  const renderer = new THREE.WebGLRenderer({canvas, antialias: true, alpha: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const reduced = !!(window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches);

  // fixed view transform: centre on the centroid, scale to a unit ball (the layout itself is frozen)
  const n = points.length;
  const toWorld = pts => {
    const c = [0, 0, 0];
    for (const p of pts) { c[0] += p.x; c[1] += p.y; c[2] += p.z; }
    c.forEach((_, k) => { c[k] /= Math.max(pts.length, 1); });
    let rad = 1e-6;
    for (const p of pts) rad = Math.max(rad, Math.hypot(p.x - c[0], p.y - c[1], p.z - c[2]));
    return pts.map(p => new THREE.Vector3((p.x - c[0]) / rad, (p.y - c[1]) / rad, (p.z - c[2]) / rad));
  };
  const world = toWorld(points);
  const kindOf = i => (o.kind ? o.kind(i) : (points[i].lang === 'en' ? 'en' : 'other'));
  const baseSize = i => { const k = kindOf(i); return k === 'sent' ? BASE * 1.9 : k.startsWith('nbr') ? BASE * 0.6 : BASE; };
  const baseAlpha = i => (!o.kind ? 0.8 : kindOf(i).startsWith('nbr') ? 0.5 : 0.9);   // Languages map keeps the alpha 0.8
  const isWord = i => !kindOf(i).startsWith('nbr');

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(45, 1, 0.05, 50);
  const HOME = o.home ? new THREE.Vector3(...o.home) : new THREE.Vector3(0.85, 0.7, 1.75);
  camera.position.copy(HOME);
  const controls = new OrbitControls(camera, canvas);
  controls.cursorStyle = 'grab';                    // OrbitControls writes the cursor inline ('auto' by default); keep the grab/grabbing feel
  Object.assign(controls, {enableDamping: !reduced, dampingFactor: 0.08, autoRotate: !reduced, autoRotateSpeed: 0.5, minDistance: 0.4, maxDistance: 5});
  controls.saveState();

  // the wheel never traps the page scroll. It zooms only once the view is engaged (a press inside the stage, or keyboard
  // focus on the canvas; a trackpad pinch arrives as ctrl+wheel and always zooms), only while the camera can still move that way, and
  // never for a non-cancelable wheel (a page scroll already in flight). Otherwise the event is stopped in the capture phase on the stage,
  // before OrbitControls sees it, and the page scrolls as usual; a short hint says how to zoom.
  const hintEl = stage.querySelector('.wheel-hint');
  let engaged = document.activeElement === canvas, hintTimer = 0;
  const hint = on => { if (!hintEl) return; clearTimeout(hintTimer); hintEl.hidden = !on; if (on) hintTimer = setTimeout(() => { hintEl.hidden = true; }, 1600); };
  const onEngage = () => { engaged = true; hint(false); };
  const onStageLeave = () => { engaged = document.activeElement === canvas; };
  const onBlur = () => { engaged = false; };
  const onWheel = ev => {
    const d = camera.position.distanceTo(controls.target);
    const atLimit = ev.deltaY < 0 ? d <= controls.minDistance * 1.01 : ev.deltaY > 0 ? d >= controls.maxDistance * 0.99 : true;
    if (ev.cancelable && (engaged || ev.ctrlKey) && !atLimit) return;      // OrbitControls zooms and keeps the page still
    ev.stopPropagation();
    if (!engaged && !ev.ctrlKey) hint(true);
  };
  on(stage, 'pointerdown', onEngage, {capture: true});
  on(stage, 'pointerleave', onStageLeave);
  on(canvas, 'focus', onEngage);
  on(canvas, 'blur', onBlur);
  on(stage, 'wheel', onWheel, {capture: true, passive: true});

  const pos = new Float32Array(n * 3), col = new Float32Array(n * 3), shape = new Float32Array(n), size = new Float32Array(n), alpha = new Float32Array(n);
  world.forEach((v, i) => { pos.set([v.x, v.y, v.z], 3 * i); shape[i] = o.kind ? (kindOf(i) === 'sent' ? SHAPE.outlier : kindOf(i).endsWith('en') ? SHAPE.en : SHAPE.other) : shapeOf(points[i]); size[i] = baseSize(i); alpha[i] = baseAlpha(i); });
  let anim = null, fade = reduced ? null : {t0: 0, ms: 450};   // points fade in; morph() glides between layouts
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  g.setAttribute('color', new THREE.BufferAttribute(col, 3));
  g.setAttribute('aSize', new THREE.BufferAttribute(size, 1));
  g.setAttribute('aAlpha', new THREE.BufferAttribute(alpha, 1));
  g.setAttribute('aShape', new THREE.BufferAttribute(shape, 1));
  const mat = new THREE.ShaderMaterial({vertexShader: VERT, fragmentShader: FRAG, vertexColors: true, transparent: true, depthWrite: false,
    uniforms: {uScale: {value: 400}, uPx: {value: renderer.getPixelRatio()}}});
  const cloud = new THREE.Points(g, mat);
  cloud.frustumCulled = false;
  scene.add(cloud);

  const seen = new Set(), verts = [];
  points.forEach((p, i) => {
    if (!p.pair || p.partner < 0) return;
    const key = Math.min(i, p.partner) + ':' + Math.max(i, p.partner);
    if (seen.has(key)) return;
    seen.add(key); verts.push(world[i], world[p.partner]);
  });
  const lineMat = new THREE.LineBasicMaterial({transparent: true, opacity: 0.4, depthWrite: false});
  const lineGeo = new THREE.BufferGeometry().setFromPoints(verts);
  if (verts.length) scene.add(new THREE.LineSegments(lineGeo, lineMat));
  stage.dataset.links = String(verts.length / 2);
  // a dashed drift line between the two sentence markers (Examples view), the XAI A-B line idea
  const sents = points.map((_, i) => i).filter(i => kindOf(i) === 'sent');
  let drift = null;
  if (sents.length === 2) {
    const dg = new THREE.BufferGeometry().setFromPoints([world[sents[0]], world[sents[1]]]);
    drift = new THREE.Line(dg, new THREE.LineDashedMaterial({transparent: true, opacity: 0.85, dashSize: 0.05, gapSize: 0.03}));
    drift.computeLineDistances(); scene.add(drift);
  }

  const glow = glowTexture(THREE);
  const haloMat = new THREE.SpriteMaterial({map: glow, transparent: true, depthWrite: false});
  const halo = new THREE.Sprite(haloMat);
  halo.scale.setScalar(0.3); halo.visible = false; scene.add(halo);

  const tags = points.map((_, i) => { const s = document.createElement('span'); s.className = 'tag' + (o.tagClass ? ' ' + o.tagClass(i) : ''); layer.append(s); return s; });
  let focus = -1, hover = -1, showAll = o.labelsOf === 'words', dirty = true, raf = 0, dead = false, colours = {};
  const colourOf = i => { const k = kindOf(i); return k === 'sent' ? colours.sent : k.endsWith('en') ? colours.en : colours.other; };

  function paint() {                                  // colours from the CSS tokens (called again on a theme change)
    const cs = getComputedStyle(stage), tok = k => cs.getPropertyValue(k).trim();
    colours = {en: tok('--series-1') || tok('--en') || '#297de3', other: tok('--series-2') || tok('--tr') || '#b5446e', sent: tok('--mark') || '#6b5ca5'};
    const tmp = new THREE.Color();
    points.forEach((p, i) => { tmp.setStyle(colourOf(i), THREE.LinearSRGBColorSpace); col.set([tmp.r, tmp.g, tmp.b], 3 * i); });   // the shader writes these as-is: keep the token's sRGB values
    g.attributes.color.needsUpdate = true;
    lineMat.color.set(tok('--muted-mark') || tok('--muted') || '#8f8d86');
    if (drift) drift.material.color.set(tok('--text') || tok('--ink') || '#1a1a19');
    const light = cs.colorScheme === 'light';         // additive glow is invisible on a light background
    haloMat.blending = light ? THREE.NormalBlending : THREE.AdditiveBlending;
    haloMat.opacity = light ? 0.4 : 0.75; haloMat.needsUpdate = true;
    tags.forEach((s, i) => { s.style.color = colourOf(i); });
    dirty = true;
  }
  function emphasis() {
    for (let i = 0; i < n; i++) size[i] = i === focus || i === hover ? Math.max(BIG, baseSize(i) * 1.6) : baseSize(i);
    g.attributes.aSize.needsUpdate = true;
    const k = hover >= 0 ? hover : focus;
    halo.visible = k >= 0;
    if (k >= 0) { halo.position.copy(world[k]); haloMat.color.set(colourOf(k)); }
    dirty = true;
  }
  // labels are placed greedily (focused/hovered first, then sentence words, then nearer points); a label that would overlap
  // one already placed tries a nudge up or down and is otherwise hidden until hovered or focused (the point table lists every word).
  const DY = [0, -15, 15, -29, 29];
  function paintTags() {
    const w = canvas.clientWidth, h = canvas.clientHeight, v = new THREE.Vector3(), cand = [];
    tags.forEach((s, i) => {
      const on = i === focus || i === hover, text = on || showAll === 'all' || (showAll && isWord(i)) ? o.label(i) : '';
      if (s.textContent !== text) { s.textContent = text; s._w = 0; }
      if (s._on !== on) { s.classList.toggle('on', on); s._on = on; s._w = 0; }
      if (!text) { s.style.display = 'none'; return; }
      v.copy(world[i]).project(camera);
      const vis = v.z < 1 && Math.abs(v.x) < 1.05 && Math.abs(v.y) < 1.05;
      if (!vis) { s.style.display = 'none'; return; }
      cand.push({s, i, on, z: v.z, x: (v.x + 1) / 2 * w, y: (1 - v.y) / 2 * h});
    });
    cand.sort((a, b) => (b.on - a.on) || (isWord(b.i) - isWord(a.i)) || (a.z - b.z));
    const placed = [], hit = (r) => placed.some(q => r.l < q.r + 3 && r.r + 3 > q.l && r.t < q.b + 1 && r.b + 1 > q.t);
    for (const c of cand) {
      const s = c.s;
      s.style.display = '';
      if (!s._w) { s._w = s.offsetWidth; s._h = s.offsetHeight || 16; }
      let box = null, dy = 0;
      for (const d of DY) {
        const r = {l: c.x + 8, r: c.x + 8 + s._w, t: c.y - 20 + d, b: c.y - 20 + d + s._h};
        if (!hit(r)) { box = r; dy = d; break; }
      }
      if (!box && !c.on) { s.style.display = 'none'; continue; }
      if (!box) box = {l: c.x + 8, r: c.x + 8 + s._w, t: c.y - 20, b: c.y - 20 + s._h};
      placed.push(box);
      s.style.transform = 'translate(' + c.x.toFixed(1) + 'px,' + (c.y + dy).toFixed(1) + 'px)';
    }
  }
  function size_() {
    const w = stage.clientWidth, h = stage.clientHeight;
    if (!w || !h) return;                             // hidden (tab switched away): keep the last size, redraw when shown
    // F3: fit the cloud into the area above the bottom-left legend/caption pills (frame of height h - r at the top).
    const bl = stage.querySelector('.overlay.bl'), r = bl ? Math.min(bl.offsetHeight + 12, h * 0.4) : 0;
    renderer.setSize(w, h, false); camera.aspect = w / h;
    if (r > 0) { const f = (h - r) / h, W = w * f; camera.setViewOffset(W, h - r, (W - w) / 2, 0, w, h); }
    else camera.clearViewOffset();
    camera.updateProjectionMatrix();
    mat.uniforms.uScale.value = h * 0.9; dirty = true;
  }
  const ease = t => (t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2);
  function step(now) {                                // motion: fade-in alpha and layout morph, both eased and reduced-motion aware
    let busy = false;
    if (fade) {
      if (!fade.t0) fade.t0 = now;
      const t = Math.min(1, (now - fade.t0) / fade.ms), e = ease(t);
      for (let i = 0; i < n; i++) alpha[i] = baseAlpha(i) * e;
      g.attributes.aAlpha.needsUpdate = true; busy = true;
      if (t >= 1) fade = null;
    }
    if (anim) {
      const t = Math.min(1, (now - anim.t0) / anim.ms), e = ease(t);
      for (let i = 0; i < n; i++) {
        const a = anim.from[i], b = anim.to[i];
        world[i].set(a.x + (b.x - a.x) * e, a.y + (b.y - a.y) * e, a.z + (b.z - a.z) * e);
        pos.set([world[i].x, world[i].y, world[i].z], 3 * i);
      }
      g.attributes.position.needsUpdate = true; relink(); busy = true;
      if (t >= 1) anim = null;
    }
    return busy;
  }
  function relink() {                                 // move the pair lines and the drift line with their points
    const lp = lineGeo.attributes.position;
    if (lp) {
      const s2 = new Set(); let j = 0;
      points.forEach((p, i) => {
        if (!p.pair || p.partner < 0) return;
        const key = Math.min(i, p.partner) + ':' + Math.max(i, p.partner);
        if (s2.has(key)) return;
        s2.add(key); lp.setXYZ(j++, world[i].x, world[i].y, world[i].z); lp.setXYZ(j++, world[p.partner].x, world[p.partner].y, world[p.partner].z);
      });
      lp.needsUpdate = true;
    }
    if (drift) { const dp = drift.geometry.attributes.position; dp.setXYZ(0, world[sents[0]].x, world[sents[0]].y, world[sents[0]].z); dp.setXYZ(1, world[sents[1]].x, world[sents[1]].y, world[sents[1]].z); dp.needsUpdate = true; drift.computeLineDistances(); }
    if (halo.visible) { const k = hover >= 0 ? hover : focus; if (k >= 0) halo.position.copy(world[k]); }
  }
  function loop(now) {
    if (dead) return;
    raf = requestAnimationFrame(loop);
    if (!canvas.clientWidth) return;
    const moved = controls.update();
    if (step(now || performance.now()) || moved || dirty) {
      renderer.render(scene, camera); paintTags(); dirty = false;
      stage.dataset.rendered = String(Number(stage.dataset.rendered || 0) + 1);
    }
  }

  function showTip(i, x, y) {
    if (i < 0) { tip.hidden = true; return; }
    tip.replaceChildren();
    const h = document.createElement('div'); h.className = 'tip-title'; h.textContent = o.label(i);
    const m = document.createElement('div'); m.className = 'meta'; m.textContent = o.describe(i);
    tip.append(h, m); tip.hidden = false;
    const W = stage.clientWidth, H = stage.clientHeight;
    tip.style.left = Math.max(8, Math.min(x + 14, W - tip.offsetWidth - 8)) + 'px';
    tip.style.top = Math.max(8, Math.min(y + 14, H - tip.offsetHeight - 8)) + 'px';
  }
  const screenOf = i => {
    const v = world[i].clone().project(camera);
    return [(v.x + 1) / 2 * canvas.clientWidth, (1 - v.y) / 2 * canvas.clientHeight];
  };
  function setFocus(i) {
    focus = i; emphasis();
    if (i >= 0) { stopRotate(); const [x, y] = screenOf(i); showTip(i, x, y); } else if (hover < 0) showTip(-1);
    o.onFocus(i);
  }
  function stopRotate() { if (controls.autoRotate) { controls.autoRotate = false; o.onRotate(false); } }

  const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
  ray.params.Points.threshold = 0.035;
  const pick = ev => {
    const r = canvas.getBoundingClientRect();
    ndc.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
    ray.setFromCamera(ndc, camera);
    const hits = ray.intersectObject(cloud);
    if (!hits.length) return -1;
    hits.sort((a, b) => a.distanceToRay - b.distanceToRay);
    return hits[0].index;
  };
  let down = null;
  on(canvas, 'pointerdown', ev => { down = [ev.clientX, ev.clientY]; if (hover >= 0) { hover = -1; emphasis(); if (focus < 0) showTip(-1); } });   // a drag never carries a hover tooltip
  on(canvas, 'pointerup', ev => {
    if (!down || Math.hypot(ev.clientX - down[0], ev.clientY - down[1]) > 5) { down = null; return; }
    down = null;
    const i = pick(ev);
    setFocus(i);
  });
  on(canvas, 'pointermove', ev => {
    if (ev.buttons) return;
    const i = pick(ev), r = canvas.getBoundingClientRect();
    if (i !== hover) { hover = i; canvas.style.cursor = i >= 0 ? 'pointer' : 'grab'; emphasis(); }
    if (i >= 0) showTip(i, ev.clientX - r.left, ev.clientY - r.top); else if (focus >= 0) { const [x, y] = screenOf(focus); showTip(focus, x, y); } else showTip(-1);
  });
  on(canvas, 'pointerleave', () => { hover = -1; canvas.style.cursor = 'grab'; emphasis(); if (focus < 0) showTip(-1); });   // back to the grab cursor
  on(canvas, 'keydown', ev => {
    const go = i => { ev.preventDefault(); setFocus(i); };
    if (ev.key === 'ArrowRight' || ev.key === 'ArrowDown') go(focus < 0 ? 0 : (focus + 1) % n);
    else if (ev.key === 'ArrowLeft' || ev.key === 'ArrowUp') go(focus < 0 ? n - 1 : (focus + n - 1) % n);
    else if (ev.key === 'Home') go(0);
    else if (ev.key === 'End') go(n - 1);
    else if (ev.key === 'Escape' && focus >= 0) { ev.stopPropagation(); go(-1); }
    else if ((ev.key === 'Enter' || ev.key === ' ') && focus >= 0) go(focus);
  });
  on(canvas, 'focus', () => { stopRotate(); dirty = true; });
  controls.addEventListener('start', stopRotate);
  controls.addEventListener('change', () => { dirty = true; });
  const ro = new ResizeObserver(size_); ro.observe(stage); { const blo = stage.querySelector('.overlay.bl'); if (blo) ro.observe(blo); }
  const onTheme = () => paint();
  window.addEventListener('themechange', onTheme);

  stage.dataset.points = String(n);
  stage.screenOf = i => { const r = canvas.getBoundingClientRect(), [x, y] = screenOf(i); return [r.left + x, r.top + y]; };
  paint(); size_(); loop();

  return {
    rotating: () => controls.autoRotate,
    reduced,
    rotate(on) { if (reduced) return false; controls.autoRotate = on; dirty = true; return on; },
    labels(on) { showAll = on ? 'all' : (o.labelsOf === 'words'); dirty = true; },
    reset() { controls.reset(); camera.position.copy(HOME); setFocus(-1); dirty = true; },
    focus: setFocus,
    morph(next) {                                     // glide every point to its place in another layout (same indices)
      if (next.length !== n) return false;
      const to = toWorld(next);
      if (reduced) { to.forEach((v, i) => { world[i].copy(v); pos.set([v.x, v.y, v.z], 3 * i); }); g.attributes.position.needsUpdate = true; relink(); dirty = true; return true; }
      anim = {from: world.map(v => v.clone()), to, t0: performance.now(), ms: 900};
      return true;
    },
    dispose() {
      dead = true; cancelAnimationFrame(raf); ro.disconnect(); controls.dispose();
      ac.abort(); hint(false);                        // every stage/canvas listener of this mount goes with it (the canvas is reused)
      window.removeEventListener('themechange', onTheme);
      g.dispose(); mat.dispose(); lineGeo.dispose(); lineMat.dispose(); haloMat.dispose(); glow.dispose();
      renderer.dispose();                             // no forceContextLoss, the same canvas is remounted for the next pair
      layer.replaceChildren(); tip.hidden = true;
    },
  };
}
