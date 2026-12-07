// Main: colour theme. Overtone's one-button light/dark toggle over the storage/query handling of
// the Fable theme switch (adapted from the XAI Project 2 demo "Lost in Space", MIT; copyright holder named in the page footer tagline). Loaded as a plain
// script in <head> so <html data-theme> is set before the first paint. ?theme=light|dark forces the palette for this page view only
// (deep links and screenshots). Every storage access is in try/catch. A "themechange" event lets the 3-D view re-read its colours.
(() => {
  const KEY = 'driftlens.theme', root = document.documentElement;
  const sys = window.matchMedia ? window.matchMedia('(prefers-color-scheme: dark)') : null;
  let choice = null;
  try { const v = localStorage.getItem(KEY); if (v === 'light' || v === 'dark') choice = v; } catch (e) { /* storage blocked */ }
  try { const q = new URLSearchParams(location.search).get('theme'); if (q === 'light' || q === 'dark') choice = q; } catch (e) { /* keep */ }
  const mode = () => choice || (sys && sys.matches ? 'dark' : 'light');
  function apply(announce) {
    const m = mode();
    root.dataset.theme = m;
    const b = document.getElementById('theme');
    if (b) { const label = 'Switch to ' + (m === 'dark' ? 'light' : 'dark') + ' theme'; b.setAttribute('aria-label', label); b.title = label; }
    if (announce) window.dispatchEvent(new Event('themechange'));
  }
  apply(false);
  if (sys && sys.addEventListener) sys.addEventListener('change', () => { if (!choice) apply(true); });
  function wire() {
    const b = document.getElementById('theme');
    if (!b || b.dataset.wired) return;
    b.dataset.wired = '1';
    b.addEventListener('click', () => {
      choice = mode() === 'dark' ? 'light' : 'dark';
      try { localStorage.setItem(KEY, choice); } catch (e) { /* this page view only */ }
      apply(true);
    });
    apply(false);
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', wire); else wire();
})();
