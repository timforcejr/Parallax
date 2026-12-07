// Node.js check of the pruned int8 LaBSE through the vendored transformers.js 3.8.1 (wasm, 1 thread).
// Usage: node src/bench_scorer_node.mjs <vendor dist dir> <model dir> <pairs.json> <out.json>
// Optional 5th arg: transformers.js dtype (default q8 -> onnx/model_quantized.onnx; fp32 -> onnx/model.onnx).
// pairs.json = [{group,id,en,tr}, ...]. The model dir is served from an in-process HTTP server on 127.0.0.1
// (ephemeral port); every non-loopback fetch is refused, so nothing is downloaded. Output holds ids and
// cosines only (no sentence text). Peak RSS is measured outside (e.g. /usr/bin/time -v).
import fs from "node:fs";
import http from "node:http";
import path from "node:path";
import { pathToFileURL } from "node:url";

const [distDir, modelDir, pairsPath, outPath, dtype = "q8"] = process.argv.slice(2);
if (!outPath) { console.error("usage: bench_scorer_node.mjs <dist> <modelDir> <pairs.json> <out.json>"); process.exit(2); }

const realFetch = globalThis.fetch;
globalThis.fetch = (url, opts) => {
  const u = new URL(typeof url === "string" ? url : url.url ?? String(url));
  if (u.hostname !== "127.0.0.1") return Promise.reject(new Error("blocked non-local fetch: " + u.origin));
  return realFetch(url, opts);
};

const server = http.createServer((req, res) => {
  const rel = decodeURIComponent(new URL(req.url, "http://x").pathname).replace(/^\/scorer\//, "");
  const p = path.resolve(modelDir, rel);
  if (!p.startsWith(path.resolve(modelDir) + path.sep) || !fs.existsSync(p) || fs.statSync(p).isDirectory()) {
    res.writeHead(404); res.end(); return;
  }
  res.writeHead(200, { "Content-Length": fs.statSync(p).size });
  fs.createReadStream(p).pipe(res);
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
const port = server.address().port;

const t0 = performance.now();
// The browser bundle picks onnxruntime-node (not shipped) when process.release.name === "node"; hide that
// during import so it uses its bundled onnxruntime-web (wasm), exactly as a browser page would.
const realRelease = Object.getOwnPropertyDescriptor(process, "release");
Object.defineProperty(process, "release", { value: { name: "browser-emulation" }, configurable: true });
const tjs = await import(pathToFileURL(path.join(distDir, "transformers.min.js")).href);
Object.defineProperty(process, "release", realRelease);
const { env, AutoTokenizer, AutoModel } = tjs;
env.allowRemoteModels = false;
env.allowLocalModels = true;
env.useBrowserCache = false;
env.localModelPath = `http://127.0.0.1:${port}/`;
env.backends.onnx.wasm.numThreads = 1;
env.backends.onnx.wasm.proxy = false;
env.backends.onnx.wasm.wasmPaths = {
  mjs: pathToFileURL(path.join(distDir, "ort-wasm-simd-threaded.jsep.mjs")).href,
  wasm: pathToFileURL(path.join(distDir, "ort-wasm-simd-threaded.jsep.wasm")).href,
};
env.backends.onnx.wasm.wasmBinary = fs.readFileSync(path.join(distDir, "ort-wasm-simd-threaded.jsep.wasm"));

const tok = await AutoTokenizer.from_pretrained("scorer");
const model = await AutoModel.from_pretrained("scorer", { dtype, device: "wasm" });
const tLoad = (performance.now() - t0) / 1000;
const memAfterLoad = process.memoryUsage();
const rssAfterLoad = memAfterLoad.rss;

async function embed(text) {
  const inp = await tok(text);
  const out = await model(inp);
  return out.sentence_embedding.data;
}
const pairs = JSON.parse(fs.readFileSync(pairsPath, "utf8"));
await embed(pairs[0].en);                                   // warm-up, not timed
let nSent = 0, tEnc = 0;
const res = [];
for (const p of pairs) {
  const t = performance.now();
  const a = await embed(p.en), b = await embed(p.tr);
  tEnc += performance.now() - t; nSent += 2;
  let c = 0; for (let i = 0; i < a.length; i++) c += a[i] * b[i];
  res.push({ group: p.group, id: p.id, cos: c });
}
const out = {
  node: process.version, transformers_js: env.version, backend: "wasm", threads: 1, dtype,
  n_pairs: res.length, n_sentences_timed: nSent,
  seconds_per_sentence: tEnc / 1000 / nSent, load_seconds: tLoad,
  rss_after_load_mb: rssAfterLoad / 1e6,
  mem_after_load_mb: Object.fromEntries(Object.entries(memAfterLoad).map(([k, v]) => [k, v / 1e6])), rss_end_mb: process.memoryUsage().rss / 1e6, pairs: res,
};
fs.writeFileSync(outPath, JSON.stringify(out, null, 1));
console.log(JSON.stringify({ ...out, pairs: undefined }));
server.close();
process.exit(0);
