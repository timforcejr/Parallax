// Live model: the pure part of the switch (no DOM, no network), so node can test it (src/tests/test_main_live_model.py).
// States: off -> confirm (notice shown, nothing fetched) -> loading (worker started) -> on; every failure and every toggle while
// confirm/loading/on returns to off. Only the 'confirm' event in state 'confirm' emits 'start-worker': nothing under the model path
// is requested before the visitor has read the notice and clicked to load.

export const NOTICE = 'Loads a ~370 MB model into this browser tab (about 2 GB of memory while on). Desktop or laptop only. Nothing you type leaves your device.';
export const MSG = {
  device: 'This device probably cannot hold the model.',
  missing: 'The live model is not included in this build.',
  other: 'The live model could not start in this browser. The rest of the page works as before.',
};
export const MIN_DEVICE_MEMORY_GB = 4;
export const NARROW_PX = 900;

// navigator.deviceMemory < 4 GB, or a phone/tablet (mobile UA or coarse pointer) with a narrow viewport: too small for a ~2 GB tab.
export function deviceVerdict({deviceMemory, ua = '', coarse = false, width = 1280} = {}) {
  if (typeof deviceMemory === 'number' && deviceMemory > 0 && deviceMemory < MIN_DEVICE_MEMORY_GB) return {ok: false, reason: 'memory'};
  const mobile = /Android|iPhone|iPad|iPod|Mobile|Silk|Kindle|Opera Mini/i.test(ua);
  if ((mobile || coarse) && width < NARROW_PX) return {ok: false, reason: 'small'};
  return {ok: true, reason: null};
}

// Map a worker/runtime failure message to the visitor-facing kind. Memory exhaustion -> device; a missing file -> missing.
export function failKind(message = '', name = '') {
  const m = String(message);
  if (name === 'RangeError' || /out of memory|memory|Aborted\(|\bOOM\b|allocat/i.test(m)) return 'device';
  if (/\b404\b|not found|could not locate|dynamically imported module|was not found locally|failed to fetch/i.test(m)) return 'missing';
  return 'other';
}

export const initial = () => ({state: 'off', message: null});

// reduce(state, event) -> {state, message, effects}. Events: toggle {device}, confirm, cancel, ready, fail {kind}.
export function reduce(s, ev) {
  const to = (state, effects = [], message = null) => ({state, message, effects});
  switch (ev.type) {
    case 'toggle':
      if (s.state === 'off') {
        if (ev.device && !ev.device.ok) return to('off', ['show-panel'], MSG.device);
        return to('confirm', ['show-panel', 'show-notice']);
      }
      if (s.state === 'confirm') return to('off', ['hide-panel']);
      return to('off', ['stop-worker', 'disable-slot', 'hide-panel']);          // loading or on: unload
    case 'confirm':
      if (s.state !== 'confirm') return to(s.state, [], s.message);
      return to('loading', ['hide-notice', 'start-worker']);
    case 'cancel':
      if (s.state === 'confirm') return to('off', ['hide-panel']);
      return to(s.state, [], s.message);
    case 'ready':
      if (s.state !== 'loading') return to(s.state, [], s.message);
      return to('on', ['enable-slot']);
    case 'fail':
      if (s.state !== 'loading' && s.state !== 'on') return to(s.state, [], s.message);
      return to('off', ['stop-worker', 'disable-slot', 'show-panel'], MSG[ev.kind] || MSG.other);
    default:
      return to(s.state, [], s.message);
  }
}

// Where a cosine sits against the page's own reference lines for that language (neutral wording, no verdict).
export function placement(cos, p95, median) {
  if (!(typeof cos === 'number' && isFinite(cos))) return '';
  if (cos < p95) return 'below the random-pair p95: in the range where 95% of mismatched pairs sit';
  if (cos < median) return 'between the random-pair p95 and the faithful median';
  return 'at or above the faithful median';
}

// Same-origin model base only (the page never fetches from another host); returns an absolute URL ending in '/' or null.
export function resolveBase(base, pageUrl) {
  try {
    const page = new URL(pageUrl), u = new URL(base || './scorer/', page);
    if (u.origin !== page.origin) return null;
    return u.href.endsWith('/') ? u.href : u.href + '/';
  } catch (e) { return null; }
}

// the in-browser draft translators are gone; a plain link opens Google Translate in a new tab instead.
// Google's codes for the page's pairs. gtHref keeps the link's own host and path (index.html holds the only URL), sets English as
// the source and the pair's language as the target, and drops every other parameter: no sentence text (text=) or mode (op=) ever.
export const GT_LANG = {zh: 'zh-CN', hi: 'hi'};
export function gtHref(href, lang) {
  const u = new URL(href);
  u.search = ''; u.hash = '';
  u.searchParams.set('sl', 'en'); u.searchParams.set('tl', GT_LANG[lang] || GT_LANG.zh);
  return u.href;
}
