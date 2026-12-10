// Node entry: onnxruntime-node when installed, else onnxruntime-web's WASM build; reads models from a folder.
//
//   import { createThaiASR, readAudioFile } from "asr-thai-js/node";
//   const asr = await createThaiASR();                               // Typhoon mini ships with the package
//   const { text } = await asr.transcribe(await readAudioFile("clip.wav"));
import fs from "node:fs";
import path from "node:path";
import os from "node:os";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import { MODELS, loadModel, decodeWav, SAMPLE_RATE } from "./core.js";
export * from "./core.js";

/** Folder with the model files shipped with this package (Typhoon ASR Edge, small). */
export const MODEL_DIR = path.join(path.dirname(path.dirname(fileURLToPath(import.meta.url))), "models");

/**
 * @param {object} [o]
 * @param {keyof MODELS} [o.model]  default "typhoon-mini"; the others need their folder in `modelDir`
 * @param {string} [o.modelDir]  folder that holds the model folders (default: this package's models/)
 * @param {number} [o.threads]  CPU threads (default: cores, at most 8)
 * @param {object} [o.ort]  an ONNX Runtime module to use instead of onnxruntime-node / onnxruntime-web
 */
export async function createThaiASR({ model = "typhoon-mini", modelDir = MODEL_DIR, threads, ort } = {}) {
  threads ??= Math.min(8, os.availableParallelism?.() ?? os.cpus().length);
  let runtime = ort, backend = "custom", executionProviders = ["cpu"], sessionOptions = {};
  if (!runtime) {
    try { runtime = await import("onnxruntime-node"); backend = "onnxruntime-node"; sessionOptions = { intraOpNumThreads: threads }; }
    catch { runtime = await import("onnxruntime-web/wasm"); runtime.env.wasm.numThreads = 1; backend = "onnxruntime-web (wasm)"; executionProviders = ["wasm"]; }
  }
  const loadFile = async (p, kind) => {
    const file = path.join(modelDir, p);
    if (!fs.existsSync(file)) {
      const m = MODELS[model];
      throw new Error(`asr-thai-js: ${file} not found.${m && !m.bundled ? ` The "${model}" model (${m.mb} MB) is not shipped with the package: download it and pass modelDir.` : ""}`);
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
