// Node entry: onnxruntime-node when installed, else onnxruntime-web's WASM build; reads models from a folder.
//
//   import { createThaiASR, readAudioFile } from "asr-thai-js/node";
//   const asr = await createThaiASR();                               // Paxa int8 when its folder is found, else Typhoon mini (shipped)
//   const { text } = await asr.transcribe(await readAudioFile("clip.wav"));
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { MODELS, PAXA_URL, PAXA_FILES, paxaRemotePath, loadModel, decodeWav, SAMPLE_RATE } from "./core.js";
export * from "./core.js";

/** Folder with the model files shipped with this package (Typhoon ASR Edge, small). */
export const MODEL_DIR = path.join(path.dirname(path.dirname(fileURLToPath(import.meta.url))), "models");

/** Where model folders are looked for by default: $ASR_THAI_MODEL_DIR, ~/.cache/asr-thai-js/models, then this package's models/. */
export const defaultModelDirs = () => [process.env.ASR_THAI_MODEL_DIR, path.join(os.homedir(), ".cache", "asr-thai-js", "models"), MODEL_DIR].filter(Boolean);

const cacheDir = () => path.join(os.homedir(), ".cache", "asr-thai-js", "models");

/** Download one Paxa file into the cache folder (atomic: written as .part, then renamed). */
async function downloadPaxaFile(p, quiet) {
  const url = new URL(paxaRemotePath(p), (process.env.ASR_THAI_MODEL_URL || PAXA_URL).replace(/\/?$/, "/")).href;
  const dest = path.join(cacheDir(), p);
  await fs.promises.mkdir(path.dirname(dest), { recursive: true });
  const res = await fetch(url);
  if (!res.ok) throw new Error(`cannot download ${url} (${res.status})`);
  const part = `${dest}.part`;
  await fs.promises.writeFile(part, new Uint8Array(await res.arrayBuffer()));
  await fs.promises.rename(part, dest);
  if (!quiet) console.error(`asr-thai-js: saved ${dest}`);
}

/**
 * @param {object} [o]
 * @param {keyof MODELS} [o.model]  default "paxa" (Paxa PoopeyASR-50M, int8). Paxa is downloaded on first use; if that is not possible and no
 *   model was asked for by name, "typhoon-mini" (shipped) is used and a note goes to stderr.
 * @param {string | string[]} [o.modelDir]  folder(s) that hold the model folders (default: see defaultModelDirs()). When given, nothing is downloaded.
 * @param {boolean} [o.quiet]  no progress or fallback notes on stderr
 *
 * Paxa files that are not found are downloaded once to ~/.cache/asr-thai-js/models (set ASR_THAI_OFFLINE=1 to forbid it).
 * @param {number} [o.threads]  CPU threads (default: cores, at most 8)
 * @param {object} [o.ort]  an ONNX Runtime module to use instead of onnxruntime-node / onnxruntime-web
 */
export async function createThaiASR({ model, modelDir, threads, ort, quiet = false } = {}) {
  const dirs = [].concat(modelDir ?? defaultModelDirs());
  const find = (p) => dirs.map((d) => path.join(d, p)).find((f) => fs.existsSync(f));
  const ensurePaxa = async (name) => {
    const m = MODELS[name];
    if (m?.kind !== "paxa" || modelDir !== undefined || process.env.ASR_THAI_OFFLINE) return;
    const missing = PAXA_FILES.map((f) => `${m.dir}/${f}`).filter((p) => !find(p));
    if (!missing.length) return;
    if (!quiet) console.error(`asr-thai-js: downloading ${name} (${m.mb} MB) once to ${cacheDir()} ...`);
    for (const p of missing) await downloadPaxaFile(p, true);
  };
  if (model === undefined) {
    model = "paxa";
    let why = "";
    try { await ensurePaxa(model); } catch (e) { why = ` (${e.message})`; }
    if (!find(`${MODELS.paxa.dir}/paxa.json`)) {
      if (!quiet) console.error(`asr-thai-js: Paxa model not available${why}; using typhoon-mini. Looked in ${dirs.join(", ")}. Set ASR_THAI_MODEL_DIR or modelDir to a folder with paxa-poopeyasr-50m/.`);
      model = "typhoon-mini";
    }
  } else await ensurePaxa(model);
  threads ??= Math.min(8, os.availableParallelism?.() ?? os.cpus().length);
  let runtime = ort, backend = "custom", executionProviders = ["cpu"], sessionOptions = {};
  if (!runtime) {
    try { runtime = await import("onnxruntime-node"); backend = "onnxruntime-node"; sessionOptions = { intraOpNumThreads: threads }; }
    catch { runtime = await import("onnxruntime-web/wasm"); runtime.env.wasm.numThreads = 1; backend = "onnxruntime-web (wasm)"; executionProviders = ["wasm"]; }
  }
  const loadFile = async (p, kind) => {
    const file = find(p);
    if (!file) {
      const m = MODELS[model];
      throw new Error(`asr-thai-js: ${p} not found in ${dirs.join(", ")}.${m && !m.bundled ? ` The "${model}" model (${m.mb} MB) is not in the package: it is downloaded on first use unless modelDir is set; otherwise put it in modelDir.` : ""}`);
    }
    return kind === "text" ? fs.promises.readFile(file, "utf8") : new Uint8Array(await fs.promises.readFile(file));
  };
  const asr = await loadModel(model, { ort: runtime, loadFile, executionProviders, sessionOptions });
  asr.model = model; asr.backend = backend;
  return asr;
}

/**
 * Read an audio file into 16 kHz mono samples. WAV is built in; mp3, m4a, ogg, mp4… go through `ffmpeg` when it is installed.
 * @param {string | Uint8Array} file
 */
export async function readAudioFile(file) {
  const bytes = typeof file === "string" ? await fs.promises.readFile(file) : Buffer.from(file);
  if (bytes.length > 12 && bytes.toString("ascii", 0, 4) === "RIFF" && bytes.toString("ascii", 8, 12) === "WAVE") return decodeWav(bytes);
  return new Promise((resolve, reject) => {
    const ff = spawn("ffmpeg", ["-v", "error", "-i", "pipe:0", "-ac", "1", "-ar", String(SAMPLE_RATE), "-f", "f32le", "pipe:1"], { stdio: ["pipe", "pipe", "pipe"] });
    const out = []; let err = "";
    ff.stdout.on("data", (d) => out.push(d)); ff.stderr.on("data", (d) => (err += d));
    ff.on("error", () => reject(new Error("asr-thai-js: this is not a WAV file; install ffmpeg to read other audio formats")));
    ff.on("close", (code) => {
      if (code !== 0) return reject(new Error(`asr-thai-js: ffmpeg failed: ${err.trim()}`));
      const b = Buffer.concat(out); resolve(new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength)));
    });
    ff.stdin.on("error", () => {}); ff.stdin.end(bytes);
  });
}
