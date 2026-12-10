// asr-thai-js core: Thai speech recognition on ONNX Runtime, no bundled dependencies.
//   Typhoon ASR Edge (CTC): JS mel front-end + one ONNX graph + greedy CTC
//   Paxa PoopeyASR-50M    : JS framing, mel/encoder/syllable cut in one graph, JS syllable pooling, a second graph decodes
// Every recogniser takes `ort` (onnxruntime-web / -node) and `loadFile(path, "text" | "bytes")`.

export const SAMPLE_RATE = 16000;

/** Models this package knows. `dir` is relative to the model base (folder or URL). */
export const MODELS = {
  "typhoon-mini": { kind: "typhoon", dir: "typhoon-asr-edge", file: "model.mini.onnx", mb: 21, bundled: true },
  "typhoon-lite": { kind: "typhoon", dir: "typhoon-asr-edge", file: "model.lite.onnx", mb: 33, bundled: false },
  "paxa": { kind: "paxa", dir: "paxa-poopeyasr-50m", mb: 58, bundled: false },
  "paxa-int4": { kind: "paxa", dir: "paxa-poopeyasr-50m/int4", mb: 39, bundled: false },
};

/** Where the Paxa ONNX files are downloaded from when they are not found locally (override with ASR_THAI_MODEL_URL in Node, `paxaBaseUrl` in the browser). */
export const PAXA_URL = "https://huggingface.co/Riwara26/paxa-poopeyasr-50m-onnx/resolve/main/";
export const PAXA_FILES = ["paxa.frames.onnx", "paxa.read.onnx", "paxa.json"];

/** "paxa-poopeyasr-50m/x" -> "x", "paxa-poopeyasr-50m/int4/x" -> "int4/x" (path inside the remote repo); null for other models. */
export function paxaRemotePath(p) {
  const pre = "paxa-poopeyasr-50m/";
  return p.startsWith(pre) ? p.slice(pre.length) : null;
}

/** Load a recogniser by name. */
export async function loadModel(name, { ort, loadFile, executionProviders = ["wasm"], sessionOptions = {} }) {
  const m = MODELS[name];
  if (!m) throw new Error(`asr-thai-js: unknown model "${name}" (choose ${Object.keys(MODELS).join(", ")})`);
  const o = { executionProviders, graphOptimizationLevel: "all", ...sessionOptions };
  const mk = async (file) => ort.InferenceSession.create(await loadFile(`${m.dir}/${file}`, "bytes"), o);
  if (m.kind === "typhoon") {
    const tokens = JSON.parse(await loadFile(`${m.dir}/tokens.json`, "text"));
    return new TyphoonCTC(ort, await mk(m.file), tokens, name);
  }
  const cfg = JSON.parse(await loadFile(`${m.dir}/paxa.json`, "text"));
  return new PaxaASR(ort, await mk("paxa.frames.onnx"), await mk("paxa.read.onnx"), cfg, name);
}

// ---------------------------------------------------------------- Typhoon ASR Edge
const T_FFT = 512, T_WIN = 400, HOP = 160, T_MELS = 80, PREEMPH = 0.97, LOG_GUARD = 2 ** -24, T_STRIDE = 0.08;
const hz2mel = (f) => (f < 1000 ? f / (200 / 3) : 15 + Math.log(f / 1000) / (Math.log(6.4) / 27));
const mel2hz = (m) => (m < 15 ? m * (200 / 3) : 1000 * Math.exp((Math.log(6.4) / 27) * (m - 15)));
let T_FB = null;
function tFilters() {
  const nb = T_FFT / 2 + 1, lo = hz2mel(0), hi = hz2mel(SAMPLE_RATE / 2);
  const pts = Array.from({ length: T_MELS + 2 }, (_, i) => mel2hz(lo + ((hi - lo) * i) / (T_MELS + 1)));
  const fb = new Float32Array(T_MELS * nb);
  for (let m = 0; m < T_MELS; m++) {
    const f0 = pts[m], f1 = pts[m + 1], f2 = pts[m + 2], e = 2 / (f2 - f0);
    for (let k = 0; k < nb; k++) { const f = (k * SAMPLE_RATE) / T_FFT; fb[m * nb + k] = Math.max(0, Math.min((f - f0) / (f1 - f0), (f2 - f) / (f2 - f1))) * e; }
  }
  return fb;
}
function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) { let b = n >> 1; for (; j & b; b >>= 1) j ^= b; j ^= b; if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; } }
  for (let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const x = i + k, y = x + len / 2, tr = re[y] * cr - im[y] * ci, ti = re[y] * ci + im[y] * cr;
        re[y] = re[x] - tr; im[y] = im[x] - ti; re[x] += tr; im[x] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}
const HANN = Float64Array.from({ length: T_WIN }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (T_WIN - 1)));

/** 16 kHz mono samples -> NeMo-style 80-mel features, normalised per feature: { data [80][T], T, len } */
export function melFeatures(x) {
  T_FB ||= tFilters();
  const n = x.length, nb = T_FFT / 2 + 1, y = new Float64Array(n);
  if (n) y[0] = x[0];
  for (let i = 1; i < n; i++) y[i] = x[i] - PREEMPH * x[i - 1];
  const T = 1 + Math.floor(n / HOP), len = Math.floor(n / HOP), lm = new Float64Array(T_MELS * T);
  const re = new Float64Array(T_FFT), im = new Float64Array(T_FFT), pw = new Float64Array(nb);
  for (let t = 0; t < T; t++) {
    re.fill(0); im.fill(0);
    const off = (T_FFT - T_WIN) / 2, start = t * HOP - T_FFT / 2;
    for (let i = 0; i < T_WIN; i++) { const p = start + off + i; if (p >= 0 && p < n) re[off + i] = y[p] * HANN[i]; }
    fft(re, im);
    for (let k = 0; k < nb; k++) pw[k] = re[k] * re[k] + im[k] * im[k];
    for (let m = 0; m < T_MELS; m++) { let s = 0; const o = m * nb; for (let k = 0; k < nb; k++) s += T_FB[o + k] * pw[k]; lm[m * T + t] = Math.log(s + LOG_GUARD); }
  }
  const out = new Float32Array(T_MELS * T);
  for (let m = 0; m < T_MELS; m++) {
    let mean = 0; for (let t = 0; t < len; t++) mean += lm[m * T + t]; mean /= Math.max(len, 1);
    let v = 0; for (let t = 0; t < len; t++) v += (lm[m * T + t] - mean) ** 2;
    const sd = Math.sqrt(v / Math.max(len - 1, 1)) + 1e-5;
    for (let t = 0; t < len; t++) out[m * T + t] = (lm[m * T + t] - mean) / sd;
  }
  return { data: out, T, len };
}

export class TyphoonCTC {
  constructor(ort, session, tokens, name = "typhoon-mini") { this.ort = ort; this.session = session; this.tokens = tokens; this.name = name; }
  release() { try { this.session.release?.(); } catch {} }

  /** @returns {Promise<{text:string, tokens:{text:string,start:number,end:number}[], ms:{mel:number,run:number}}>} */
  async transcribe(pcm16k) {
    const t0 = performance.now(), mel = melFeatures(pcm16k), t1 = performance.now(), o = this.ort;
    if (mel.len < 2) return { text: "", tokens: [], ms: { mel: t1 - t0, run: 0 } };
    const r = await this.session.run({
      audio_signal: new o.Tensor("float32", mel.data, [1, T_MELS, mel.T]),
      length: new o.Tensor("int64", BigInt64Array.from([BigInt(mel.len)]), [1]),
    });
    const lp = r.logprobs ?? r[this.session.outputNames[0]];
    const [, F, V] = lp.dims, d = lp.data, blank = V - 1, ids = [];
    let prev = -1;
    for (let f = 0; f < F; f++) {
      let best = 0, bv = -Infinity;
      for (let v = 0; v < V; v++) { const x = d[f * V + v]; if (x > bv) { bv = x; best = v; } }
      if (best !== prev && best !== blank) ids.push([best, f]);
      prev = best;
    }
    const toks = ids.map(([id, f], i) => ({
      text: this.tokens[id].replaceAll("▁", " "), start: +(f * T_STRIDE).toFixed(2),
      end: +((i + 1 < ids.length ? Math.min(ids[i + 1][1], f + 3) : f + 3) * T_STRIDE).toFixed(2),
    }));
    const t2 = performance.now();
    return { text: toks.map((t) => t.text).join("").trim(), tokens: toks, ms: { mel: t1 - t0, run: t2 - t1 } };
  }
}

// ---------------------------------------------------------------- Paxa PoopeyASR-50M
const P_FFT = 400;
export class PaxaASR {
  constructor(ort, frames, read, cfg, name = "paxa") { this.ort = ort; this.fs = frames; this.rs = read; this.cfg = cfg; this.name = name; }
  release() { try { this.fs.release?.(); this.rs.release?.(); } catch {} }

  /** @returns {Promise<{text:string, tokens:{text:string,start:number,end:number}[], ms:{mel:number,run:number}}>} tokens are syllables */
  async transcribe(wav) {
    const o = this.ort, c = this.cfg, t0 = performance.now(), n = Math.floor(wav.length / HOP);
    if (n < 2) return { text: "", tokens: [], ms: { mel: 0, run: 0 } };
    const T = Math.max(100, Math.ceil(n / 100) * 100), L = T * HOP;
    const e = new Float32Array(L + 400), wp = new Float32Array(L);
    wp.set(wav.subarray(0, Math.min(wav.length, L)));
    for (let i = 0; i < 200; i++) e[i] = wp[200 - i];
    e.set(wp, 200);
    for (let i = 0; i < 200; i++) e[200 + L + i] = wp[L - 2 - i];
    const fr = new Float32Array(T * P_FFT);
    for (let t = 0; t < T; t++) fr.set(e.subarray(t * HOP, t * HOP + P_FFT), t * P_FFT);
    const t1 = performance.now();
    const r = await this.fs.run({ frames: new o.Tensor("float32", fr, [T, P_FFT]), n: new o.Tensor("int64", BigInt64Array.from([BigInt(n)]), []) });
    const olen = Math.floor((n - 1) / 2) + 1, df = c.df, nq = c.nq, h = r.h.data, cut = r.cut.data, qw = r.qw.data;
    const ends = [];
    for (let t = 0; t < olen; t++) if (cut[t] > 0) ends.push(t);
    if (!ends.length) ends.push(olen - 1);
    const K = ends.length, seg = new Int32Array(olen);
    for (let t = 0, k = 0; t < olen; t++) { while (k < K - 1 && t > ends[k]) k++; seg[t] = k; }
    const cc = new Float32Array(K * nq * df), nfr = new BigInt64Array(K), s0 = new Int32Array(K + 1);
    for (let t = 0; t < olen; t++) nfr[seg[t]]++;
    for (let k = 0; k < K; k++) s0[k + 1] = s0[k] + Number(nfr[k]);
    for (let k = 0; k < K; k++) {
      const a = s0[k], b = s0[k + 1];
      for (let q = 0; q < nq; q++) {
        let mx = -Infinity; for (let t = a; t < b; t++) mx = Math.max(mx, qw[t * nq + q]);
        let sum = 0; const w = new Float32Array(b - a);
        for (let t = a; t < b; t++) { w[t - a] = Math.exp(qw[t * nq + q] - mx); sum += w[t - a]; }
        const out = k * nq * df + q * df;
        for (let t = a; t < b; t++) { const wt = w[t - a] / sum, ho = t * df; for (let d = 0; d < df; d++) cc[out + d] += wt * h[ho + d]; }
      }
    }
    const slot = [], ri = [];
    for (let k = 0; k < K; k++) { const pl = Math.min(c.up + 2 * Math.floor(Number(nfr[k]) / 12), c.upmax); for (let i = 0; i < pl; i++) { slot.push(BigInt(k)); ri.push(BigInt(i)); } }
    const P = slot.length;
    const lg = await this.rs.run({
      c: new o.Tensor("float32", cc, [K, nq * df]), nfr: new o.Tensor("int64", nfr, [K]),
      slot: new o.Tensor("int64", BigInt64Array.from(slot), [P]), ri: new o.Tensor("int64", BigInt64Array.from(ri), [P]),
    });
    const V = lg.logits.dims[1], d = lg.logits.data, per = new Array(K).fill("");
    let prev = 0;
    for (let p = 0; p < P; p++) {
      let best = 0, bv = -Infinity; for (let v = 0; v < V; v++) { const x = d[p * V + v]; if (x > bv) { bv = x; best = v; } }
      if (best !== prev && best > 1) per[Number(slot[p])] += c.chars[best];
      prev = best;
    }
    const toks = [];
    for (let k = 0; k < K; k++) if (per[k]) toks.push({ text: per[k], start: +(((k ? ends[k - 1] + 1 : 0)) * 0.02).toFixed(2), end: +((k < K - 1 ? ends[k] + 1 : olen) * 0.02).toFixed(2) });
    const t2 = performance.now();
    return { text: toks.map((t) => t.text).join(""), tokens: toks, ms: { mel: t1 - t0, run: t2 - t1 } };
  }
}

// ---------------------------------------------------------------- audio helpers
/** Linear-interpolation resample of mono samples to 16 kHz. */
export function to16k(x, rate) {
  if (rate === SAMPLE_RATE) return x;
  const n = Math.floor((x.length * SAMPLE_RATE) / rate), out = new Float32Array(n), r = rate / SAMPLE_RATE;
  for (let i = 0; i < n; i++) { const p = i * r, a = Math.floor(p), f = p - a; out[i] = x[a] * (1 - f) + x[Math.min(a + 1, x.length - 1)] * f; }
  return out;
}

/** Decode a WAV file (PCM 8/16/24/32-bit or float32, any channels) to 16 kHz mono Float32Array. */
export function decodeWav(buf) {
  const b = buf instanceof ArrayBuffer ? new Uint8Array(buf) : new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
  const dv = new DataView(b.buffer, b.byteOffset, b.byteLength), tag = (o) => String.fromCharCode(b[o], b[o + 1], b[o + 2], b[o + 3]);
  if (tag(0) !== "RIFF" || tag(8) !== "WAVE") throw new Error("asr-thai-js: not a WAV file");
  let o = 12, fmt = 1, ch = 1, rate = SAMPLE_RATE, bits = 16, d = -1, dn = 0;
  while (o + 8 <= b.length) {
    const id = tag(o), n = dv.getUint32(o + 4, true);
    if (id === "fmt ") { fmt = dv.getUint16(o + 8, true); ch = dv.getUint16(o + 10, true); rate = dv.getUint32(o + 12, true); bits = dv.getUint16(o + 22, true); if (fmt === 0xfffe) fmt = dv.getUint16(o + 32, true); }
    if (id === "data") { d = o + 8; dn = Math.min(n, b.length - d); break; }
    o += 8 + n + (n & 1);
  }
  if (d < 0) throw new Error("asr-thai-js: WAV has no data chunk");
  const bps = bits / 8, N = Math.floor(dn / bps / ch), x = new Float32Array(N);
  for (let i = 0; i < N; i++) {
    let s = 0;
    for (let c = 0; c < ch; c++) {
      const p = d + (i * ch + c) * bps;
      s += fmt === 3 ? (bits === 64 ? dv.getFloat64(p, true) : dv.getFloat32(p, true))
        : bits === 8 ? (b[p] - 128) / 128 : bits === 16 ? dv.getInt16(p, true) / 32768
        : bits === 24 ? ((b[p] | (b[p + 1] << 8) | (b[p + 2] << 16)) << 8 >> 8) / 8388608 : dv.getInt32(p, true) / 2147483648;
    }
    x[i] = s / ch;
  }
  return to16k(x, rate);
}

// ---------------------------------------------------------------- subtitles
const fmtTime = (s, sep) => { const ms = Math.round(s * 1000), h = Math.floor(ms / 3600000), m = Math.floor(ms / 60000) % 60, sc = Math.floor(ms / 1000) % 60; return `${String(h).padStart(2, "0")}:${String(m).padStart(2, "0")}:${String(sc).padStart(2, "0")}${sep}${String(ms % 1000).padStart(3, "0")}`; };

/**
 * Group tokens into subtitle cues: break at a silence longer than `gap`, or when a cue gets longer than
 * `maxChars` characters or `maxDuration` seconds.
 * @returns {{start:number,end:number,text:string}[]}
 */
export function toCues(tokens, { gap = 0.6, maxChars = 36, maxDuration = 6 } = {}) {
  const cues = []; let cur = null;
  for (const t of tokens) {
    if (cur && (t.start - cur.end > gap || (cur.text + t.text).trim().length > maxChars || t.end - cur.start > maxDuration)) { cues.push(cur); cur = null; }
    if (!cur) cur = { start: t.start, end: t.end, text: "" };
    cur.text += t.text; cur.end = t.end;
  }
  if (cur) cues.push(cur);
  return cues.map((c) => ({ ...c, text: c.text.trim() })).filter((c) => c.text);
}

/** SubRip (.srt) text from a transcribe() result (or its tokens). */
export function toSrt(resultOrTokens, options) {
  const tokens = Array.isArray(resultOrTokens) ? resultOrTokens : resultOrTokens.tokens;
  return toCues(tokens, options).map((c, i) => `${i + 1}\n${fmtTime(c.start, ",")} --> ${fmtTime(c.end, ",")}\n${c.text}\n`).join("\n");
}

/** WebVTT text from a transcribe() result (or its tokens). */
export function toVtt(resultOrTokens, options) {
  const tokens = Array.isArray(resultOrTokens) ? resultOrTokens : resultOrTokens.tokens;
  return "WEBVTT\n\n" + toCues(tokens, options).map((c) => `${fmtTime(c.start, ".")} --> ${fmtTime(c.end, ".")}\n${c.text}\n`).join("\n");
}
