// Browser entry: onnxruntime-web (WASM), model files cached with the Cache API. Works on the main thread or in a Web Worker.
//
//   import { createThaiASR } from "asr-thai-js/browser";
//   const asr = await createThaiASR({ modelBaseUrl: "/models/" });   // Paxa int8; typhoon-mini if the Paxa files are not there
//   const { text, tokens } = await asr.transcribe(pcm16k);          // Float32Array, 16 kHz mono
import { MODELS, PAXA_URL, paxaRemotePath, loadModel, to16k } from "./core.js";
export * from "./core.js";

/** iPhone / iPad (every iOS browser is WebKit; iPadOS reports itself as a Mac with touch). */
export function isAppleMobile() {
  const n = globalThis.navigator;
  return !!n && (/iPhone|iPad|iPod/.test(n.userAgent) || (/Macintosh/.test(n.userAgent) && n.maxTouchPoints > 1));
}

/**
 * @param {object} [o]
 * @param {keyof MODELS} [o.model]  "paxa" (default), "paxa-int4", "typhoon-mini", "typhoon-lite". If none is named and the Paxa files cannot be loaded, "typhoon-mini" is used
 * @param {string} [o.modelBaseUrl]  URL of the folder that holds the model folders. Default "models/" (Typhoon). Paxa is fetched from
 *   `paxaBaseUrl` (default: the Hugging Face repo, which allows cross-origin requests) unless modelBaseUrl is given.
 * @param {string} [o.paxaBaseUrl]  URL of the folder with the Paxa files (paxa.frames.onnx, paxa.read.onnx, paxa.json, int4/...)
 * @param {number} [o.threads]  WASM threads; used only when the page is cross-origin isolated. Default min(4, cores), 1 on iOS.
 * @param {string|false} [o.cacheName]  Cache API bucket for the model files; false to skip caching.
 * @param {(loaded:number, total:number, file:string)=>void} [o.onProgress]  download progress per file
 */
export async function createThaiASR({
  model, modelBaseUrl, paxaBaseUrl = PAXA_URL,
  threads = isAppleMobile() ? 1 : Math.min(4, globalThis.navigator?.hardwareConcurrency || 1),
  cacheName = "asr-thai-js-models", onProgress,
} = {}) {
  const ort = await import("onnxruntime-web/wasm");
  ort.env.wasm.numThreads = globalThis.crossOriginIsolated ? threads : 1;
  const base = new URL(modelBaseUrl ?? "models/", globalThis.location?.href).href.replace(/\/?$/, "/");
  const pbase = new URL(paxaBaseUrl, globalThis.location?.href).href.replace(/\/?$/, "/");
  const cache = cacheName && globalThis.caches ? await caches.open(cacheName).catch(() => null) : null;
  const loadFile = async (path, kind) => {
    const rp = modelBaseUrl === undefined ? paxaRemotePath(path) : null;
    const url = rp ? new URL(rp, pbase).href : new URL(path, base).href;
    let res = cache && (await cache.match(url));
    if (!res) {
      res = await fetch(url);
      if (!res.ok) throw new Error(`asr-thai-js: cannot load ${url} (${res.status})`);
      if (cache) await cache.put(url, res.clone());
    }
    if (kind === "text") return res.text();
    if (onProgress && res.body) {
      const total = +res.headers.get("content-length") || 0, parts = []; let got = 0;
      const rd = res.body.getReader();
      for (;;) { const { done, value } = await rd.read(); if (done) break; parts.push(value); got += value.length; onProgress(got, total, path); }
      const out = new Uint8Array(got); let o = 0; for (const p of parts) { out.set(p, o); o += p.length; }
      return out;
    }
    return new Uint8Array(await res.arrayBuffer());
  };
  let used = model ?? "paxa", asr;
  try { asr = await loadModel(used, { ort, loadFile }); }
  catch (e) {
    if (model !== undefined) throw e;
    console.warn(`asr-thai-js: Paxa model not available (${e.message}); using typhoon-mini from ${base}.`);
    used = "typhoon-mini"; asr = await loadModel(used, { ort, loadFile });
  }
  asr.model = used;
  return asr;
}

/** Decode any audio Blob/File/ArrayBuffer the browser can play (mp3, m4a, wav, webm…) to 16 kHz mono samples. */
export async function readAudioBlob(blob) {
  const buf = blob instanceof ArrayBuffer ? blob : await blob.arrayBuffer();
  const ctx = new (globalThis.AudioContext || globalThis.webkitAudioContext)();
  try {
    const ab = await ctx.decodeAudioData(buf.slice(0));
    const n = ab.length, mono = new Float32Array(n);
    for (let c = 0; c < ab.numberOfChannels; c++) { const d = ab.getChannelData(c); for (let i = 0; i < n; i++) mono[i] += d[i] / ab.numberOfChannels; }
    return to16k(mono, ab.sampleRate);
  } finally { ctx.close?.(); }
}
