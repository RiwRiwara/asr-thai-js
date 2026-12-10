// Regression test: Typhoon mini on three short clips (text recorded from this package's output), the WAV decoder,
// the subtitle writer. If a Paxa model folder is given (PAXA_DIR=/path/with/paxa-poopeyasr-50m) it is checked too.
import assert from "node:assert/strict";
import fs from "node:fs";
import { createThaiASR, readAudioFile, toSrt, toVtt, toCues, decodeWav } from "../src/node.js";

const clips = {
  "t0082.wav": "เช็คข้อมูลบัตรเครดิตทั้งหมดของฉัน",
  "t0018.wav": "สรุปยอดบินบัตรเครดิตบัตรหลักวันไหน",
  "t0162.wav": "โดนตัดบัตรเครดิตไปแปดร้อยเก้าสิบตรวจสอบให้หน่อยว่าค่าอะไร",
};
const dir = new URL("./audio/", import.meta.url).pathname;
const asr = await createThaiASR({ model: "typhoon-mini" });
for (const [f, want] of Object.entries(clips)) {
  const pcm = await readAudioFile(dir + f), r = await asr.transcribe(pcm);
  assert.equal(r.text, want, f);
  assert.ok(r.tokens.length && r.tokens.every((t, i, a) => t.end >= t.start && (!i || t.start >= a[i - 1].start)), "token times " + f);
  console.log("ok", f, r.text);
}
assert.equal((await asr.transcribe(new Float32Array(100))).text, "", "very short audio");
asr.release();

const cues = toCues([{ text: "สวัสดี", start: 0, end: 1 }, { text: "ครับ", start: 1, end: 1.5 }, { text: "ลาก่อน", start: 5, end: 6 }]);
assert.equal(cues.length, 2); assert.equal(cues[0].text, "สวัสดีครับ");
assert.match(toSrt([{ text: "ก", start: 0, end: 1.5 }]), /^1\n00:00:00,000 --> 00:00:01,500\nก\n/);
assert.match(toVtt([{ text: "ก", start: 0, end: 1 }]), /^WEBVTT/);
assert.equal(decodeWav(fs.readFileSync(dir + "t0082.wav")).length > 40000, true);

if (process.env.PAXA_DIR) {
  const p = await createThaiASR({ model: "paxa", modelDir: process.env.PAXA_DIR });
  const r = await p.transcribe(await readAudioFile(dir + "t0082.wav"));
  assert.equal(r.text, "เช็คข้อมูลบัตรเครดิตทั้งหมดของฉัน"); assert.ok(r.tokens.length > 5);
  console.log("ok paxa", r.text, r.tokens.length, "syllables");
}
console.log("all passed");
