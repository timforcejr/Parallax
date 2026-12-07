// Live model worker (module worker, started only after the visitor confirms the notice; js/live.js terminates it on OFF).
// Runs the C1 scorer (vocabulary-pruned LaBSE, int8 weights, onnx/model_quantized.onnx) through transformers.js 3.8.1 and its
// bundled onnxruntime-web, single-thread WASM (no cross-origin isolation needed). Every file comes from the same-origin model base
// (default ./scorer/); remote model hubs are disabled and the ORT wasm paths point at the base, so nothing goes off-host.
// The ONNX output `sentence_embedding` is the LaBSE sentence vector already pooled, passed through the dense layer and L2-normalised
// (src/build_scorer_model.py), so the cosine is the dot product, the same quantity as the offline scorer.
// Typed text stays inside this worker's memory: it is never stored, sent anywhere or logged.
// every scorer request carries ?v=<first 8 hex of that file's pinned sha256> (src/check_demo_publish.py SCORER_PINS; a test keeps
// them equal) and transformers.js caches under that versioned URL, so a returning visitor never reuses weights from older pins; cached
// entries of other pins are dropped. The bucket name stays "transformers-cache" (js/live.js "forget" deletes it).
const PIN_V = {"config.json": "5e6c1ae7", "tokenizer.json": "1d297676", "tokenizer_config.json": "9c5867ec",
  "onnx/model_quantized.onnx": "09dd1af9", "transformers.min.js": "aa5002b7", "ort-wasm-simd-threaded.jsep.mjs": "08fb86ec",
  "ort-wasm-simd-threaded.jsep.wasm": "c46655e8"};
const CACHE_NAME = "transformers-cache";
let tok = null, model = null;
const MAX_TOKENS = 256;                              // sentence-transformers LaBSE max_seq_length
const PROBE_PAGES = 24576;                           // 1.5 GiB of WASM memory (64 KiB pages): the model needs about this much

const post = m => self.postMessage(m);
const failMsg = e => ({type: 'fail', message: e && e.message ? String(e.message) : String(e), name: e && e.name ? String(e.name) : ''});

// base + rel + '?v=<pin>' for a pinned scorer file under base, else null (other URLs are left alone)
function versioned(url, base) {
  const s = String(url);
  if (!s.startsWith(base)) return null;
  const rel = s.slice(base.length).split(/[?#]/)[0];
  return Object.prototype.hasOwnProperty.call(PIN_V, rel) ? base + rel + '?v=' + PIN_V[rel] : null;
}

function memoryProbe() {
  try { const m = new WebAssembly.Memory({initial: 1, maximum: PROBE_PAGES}); m.grow(PROBE_PAGES - 1); return true; }
  catch (e) { return false; }
}

async function load(base) {
  if (!memoryProbe()) { post({type: 'fail', kind: 'device'}); return; }
  const probe = await fetch(versioned(base + 'config.json', base), {cache: 'no-cache'}).catch(() => null);
  if (!probe || !probe.ok) { post({type: 'fail', kind: 'missing'}); return; }
  await probe.arrayBuffer();
  let tjs;
  try { tjs = await import(versioned(base + 'transformers.min.js', base)); }
  catch (e) { post({type: 'fail', kind: 'missing'}); return; }
  const {env, AutoTokenizer, AutoModel} = tjs;
  const u = new URL(base), parts = u.pathname.replace(/\/$/, '').split('/'), id = parts.pop();
  const plainFetch = self.fetch.bind(self);        // transformers.js and ORT call the global fetch: add the version key there
  self.fetch = (input, init) => plainFetch((typeof input === 'string' || input instanceof URL) ? (versioned(input, base) || input) : input, init);
  env.allowRemoteModels = false;
  env.allowLocalModels = true;
  env.useBrowserCache = false;
  if (typeof caches !== 'undefined') {
    const bucket = await caches.open(CACHE_NAME);
    for (const req of await bucket.keys()) if (req.url.startsWith(base) && versioned(req.url, base) !== req.url) await bucket.delete(req);
    env.useCustomCache = true;
    env.customCache = {match: k => bucket.match(versioned(k, base) || k), put: (k, r) => bucket.put(versioned(k, base) || k, r)};
  }
  env.localModelPath = u.origin + parts.join('/') + '/';
  env.backends.onnx.wasm.numThreads = 1;
  env.backends.onnx.wasm.proxy = false;
  env.backends.onnx.wasm.wasmPaths = {mjs: versioned(base + 'ort-wasm-simd-threaded.jsep.mjs', base),
    wasm: versioned(base + 'ort-wasm-simd-threaded.jsep.wasm', base)};
  const progress_callback = p => { if (p && p.status === 'progress') post({type: 'progress', file: p.file, loaded: p.loaded, total: p.total}); };
  tok = await AutoTokenizer.from_pretrained(id, {progress_callback});
  model = await AutoModel.from_pretrained(id, {dtype: 'q8', device: 'wasm', progress_callback});
  post({type: 'starting'});
  await embed('ready');                              // warm-up on a fixed word, so the first score is not slow
  post({type: 'ready'});
}

async function embed(text) {
  const inp = await tok(text, {truncation: true, max_length: MAX_TOKENS});
  const out = await model(inp);
  return out.sentence_embedding.data;
}

self.onmessage = async ev => {
  const m = ev.data || {};
  try {
    if (m.type === 'load') await load(m.base);
    else if (m.type === 'score') {
      const a = await embed(m.en), b = await embed(m.tr);
      let c = 0; for (let i = 0; i < a.length; i++) c += a[i] * b[i];
      post({type: 'scored', id: m.id, cos: c});
    }
  } catch (e) { post(failMsg(e)); }
};
