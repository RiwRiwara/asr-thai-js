#!/usr/bin/env node
// asr-thai-js CLI: Thai speech-to-text for audio files, on this machine.
import fs from "node:fs";
import path from "node:path";
import { parseArgs } from "node:util";

const HELP = `Usage: asr-thai-js <audio file or folder>... [options]

Thai speech-to-text. WAV is built in; mp3, m4a, ogg, mp4... need ffmpeg installed.

Options:
  -m, --model <name>    paxa (default; falls back to typhoon-mini if not found), paxa-int4, typhoon-mini (shipped), typhoon-lite
      --model-dir <dir> folder that holds the model folders (needed for every model except typhoon-mini)
      --srt             write subtitles (.srt) instead of text
      --vtt             write subtitles (.vtt) instead of text
      --json            JSON: text, tokens with times (seconds)
  -o, --out <dir>       write one file per input into <dir> instead of printing
  -r, --recursive       read folders recursively
  -t, --threads <n>     CPU threads (default: number of cores, at most 8)
  -q, --quiet           no progress on stderr
  -v, --version
  -h, --help

Examples:
  asr-thai-js clip.wav
  asr-thai-js talk.wav --srt -o ./subs
  asr-thai-js clip.wav -m paxa --model-dir ./models --json`;

const AUDIO = /\.(wav|mp3|m4a|aac|ogg|opus|flac|mp4|mov|webm|mkv)$/i;
let args;
try {
  args = parseArgs({ allowPositionals: true, options: {
    model: { type: "string", short: "m" }, "model-dir": { type: "string" }, srt: { type: "boolean" }, vtt: { type: "boolean" },
    json: { type: "boolean" }, out: { type: "string", short: "o" }, recursive: { type: "boolean", short: "r" },
    threads: { type: "string", short: "t" }, quiet: { type: "boolean", short: "q" }, version: { type: "boolean", short: "v" }, help: { type: "boolean", short: "h" },
  } });
} catch (e) { console.error(`${e.message}\n\n${HELP}`); process.exit(2); }
const { values: o, positionals } = args;
if (o.help) { console.log(HELP); process.exit(0); }
if (o.version) { console.log(JSON.parse(fs.readFileSync(new URL("../package.json", import.meta.url), "utf8")).version); process.exit(0); }
if (!positionals.length) { console.error(HELP); process.exit(2); }
const log = (s) => { if (!o.quiet) process.stderr.write(s + "\n"); };

function collect(p, top = true) {
  let st; try { st = fs.statSync(p); } catch { throw new Error(`no such file or folder: ${p}`); }
  if (st.isDirectory()) { if (!top && !o.recursive) return []; return fs.readdirSync(p).sort().flatMap((f) => collect(path.join(p, f), false)); }
  return top || AUDIO.test(p) ? [p] : [];
}
let files;
try { files = positionals.flatMap((p) => collect(p)); } catch (e) { console.error(e.message); process.exit(2); }
if (!files.length) { console.error("no audio files found"); process.exit(2); }

const { createThaiASR, readAudioFile, toSrt, toVtt } = await import("../src/node.js");
let asr;
try {
  asr = await createThaiASR({ model: o.model, quiet: !!o.quiet, ...(o["model-dir"] && { modelDir: path.resolve(o["model-dir"]) }), ...(o.threads && { threads: +o.threads }) });
} catch (e) { console.error(e.message); process.exit(1); }
log(`model ${asr.model} · ${asr.backend}`);
if (o.out) fs.mkdirSync(o.out, { recursive: true });
const ext = o.srt ? ".srt" : o.vtt ? ".vtt" : o.json ? ".json" : ".txt";
let failed = 0;
for (const f of files) {
  try {
    const pcm = await readAudioFile(f), r = await asr.transcribe(pcm);
    log(`${f}: ${(pcm.length / 16000).toFixed(1)} s audio, ${Math.round(r.ms.mel + r.ms.run)} ms`);
    const body = o.srt ? toSrt(r) : o.vtt ? toVtt(r) : o.json ? JSON.stringify({ file: f, seconds: +(pcm.length / 16000).toFixed(2), text: r.text, tokens: r.tokens }, null, 2) : r.text + "\n";
    if (o.out) fs.writeFileSync(path.join(o.out, path.basename(f).replace(/\.[^.]+$/, "") + ext), body);
    else process.stdout.write(files.length > 1 && !o.srt && !o.vtt && !o.json ? `${f}\t${r.text}\n` : body);
  } catch (e) { failed++; console.error(`${f}: ${e.message}`); }
}
process.exit(failed ? 1 : 0);
