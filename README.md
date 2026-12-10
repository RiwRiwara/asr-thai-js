# asr-thai-js

**Thai speech-to-text in JavaScript — in the browser (WebAssembly) and in Node, with subtitles.**<br>
Typhoon ASR Edge and Paxa PoopeyASR-50M on ONNX Runtime · no server, no API key · audio never leaves the device

[ภาษาไทย](#ภาษาไทย)

> Unofficial: not affiliated with SCB 10X (Typhoon) or Paxa Labs. Status: 0.1.0, tested in Node; the browser entry is not yet tested in a browser.

## Models

| Name | Model | Size | In the package |
|---|---|---|---|
| `typhoon-mini` (default) | Typhoon ASR Edge, int4 | 21 MB | yes |
| `typhoon-lite` | Typhoon ASR Edge, int8 | 33 MB | no |
| `paxa` | Paxa PoopeyASR-50M, int8 | 58 MB | no |
| `paxa-int4` | Paxa PoopeyASR-50M, int4 | 39 MB | no |

On 458 synthetic Thai banking clips (optimistic: clean speech) Paxa int8 read slightly more intents correctly than
Typhoon. `paxa-int4` is smaller but misses more proper nouns; test on your own audio before choosing.
Paxa's weights are gated on Hugging Face and are **not** shipped here — see [NOTICE](NOTICE).

## Node and command line

```bash
npm install asr-thai-js onnxruntime-node      # onnxruntime-web also works (slower, one thread)
npx asr-thai-js clip.wav                      # text
npx asr-thai-js talk.wav --srt -o ./subs      # subtitles
npx asr-thai-js ./recordings -r --json        # every audio file in a folder
```

WAV is read directly; mp3, m4a, ogg, mp4… need [ffmpeg](https://ffmpeg.org/) installed.

```js
import { createThaiASR, readAudioFile, toSrt } from "asr-thai-js/node";

const asr = await createThaiASR();                         // typhoon-mini ships with the package
const result = await asr.transcribe(await readAudioFile("clip.wav"));
result.text;     // "เช็คข้อมูลบัตรเครดิตทั้งหมดของฉัน"
result.tokens;   // [{ text, start, end }] in seconds: sub-words (Typhoon) or syllables (Paxa)
toSrt(result);   // SubRip subtitles; toVtt() for WebVTT
```

Other models: `createThaiASR({ model: "paxa", modelDir: "./models" })` where `./models` holds a `paxa-poopeyasr-50m/`
folder (`paxa.frames.onnx`, `paxa.read.onnx`, `paxa.json`). `--model paxa --model-dir ./models` on the command line.

## Browser

```bash
npm install asr-thai-js onnxruntime-web
```

Serve the model folders from your site (copy `node_modules/asr-thai-js/models/` to `public/models/`), then:

```js
import { createThaiASR, readAudioBlob } from "asr-thai-js/browser";

const asr = await createThaiASR({ model: "typhoon-mini", modelBaseUrl: "/models/" });
const { text } = await asr.transcribe(await readAudioBlob(file));   // file: any audio the browser can decode
```

Model files are cached with the Cache API. Run it in a Web Worker to keep the page responsive. For multi-threaded WASM serve
the page with `Cross-Origin-Opener-Policy: same-origin` and `Cross-Origin-Embedder-Policy: require-corp`; without them it runs on
one thread. To record from a microphone, collect 16 kHz mono `Float32Array` samples (an `AudioWorklet`) and pass them to `transcribe()`.

## API

- `createThaiASR(options)` → `{ transcribe(pcm16k), release(), model }`. Options: `model`, `modelBaseUrl` / `modelDir`, `threads`; browser also `cacheName`, `onProgress`.
- `readAudioFile(path)` (Node), `readAudioBlob(blob)` (browser), `decodeWav(bytes)`, `to16k(samples, rate)` → 16 kHz mono `Float32Array`.
- `toCues(tokens, { gap, maxChars, maxDuration })`, `toSrt(result)`, `toVtt(result)`.
- Core (`asr-thai-js`): `loadModel(name, { ort, loadFile })` for any runtime; TypeScript types included.

Subtitle times come from the model's frames (Typhoon 80 ms, Paxa 20 ms); check them against your audio.

## Limits

Thai (and some English) speech. Models read whole clips: for long recordings cut at silences first. Numbers come out as spoken
Thai words ("แปดร้อยเก้าสิบ"), and proper nouns, fund codes and product names are the usual errors.

## License

Code: Apache-2.0. `models/typhoon-asr-edge/` is a conversion of Typhoon ASR Edge and is **CC BY-SA 4.0** (credit SCB 10X / Typhoon;
share adaptations under the same licence). Paxa weights: CC BY-SA 4.0, credit "Paxa PoopeyASR by Paxa Labs". See [NOTICE](NOTICE).

---

## ภาษาไทย

ถอดเสียงภาษาไทยเป็นข้อความด้วย JavaScript ทั้งในเบราว์เซอร์ (WebAssembly) และ Node พร้อมสร้างไฟล์ซับ (SRT/VTT) ไม่ต้องใช้เซิร์ฟเวอร์หรือ API key เสียงไม่ออกจากเครื่อง

```bash
npm install asr-thai-js onnxruntime-node
npx asr-thai-js clip.wav                  # ได้ข้อความ
npx asr-thai-js talk.wav --srt -o ./subs  # ได้ไฟล์ซับ
```

- ในแพ็กเกจมีโมเดล Typhoon ASR Edge ขนาดเล็ก (21 MB) ส่วน Typhoon กลาง และ Paxa ต้องดาวน์โหลดเองแล้วชี้ด้วย `modelDir` / `modelBaseUrl` (น้ำหนักของ Paxa ถูกจำกัดการเข้าถึงบน Hugging Face จึงไม่แจกในแพ็กเกจ)
- ไฟล์ WAV อ่านได้ทันที ไฟล์ mp3, m4a และอื่นๆ ต้องติดตั้ง ffmpeg
- โมเดลเป็น CC BY-SA 4.0 ต้องให้เครดิตและแชร์ต่อภายใต้ไลเซนส์เดียวกัน (ดู NOTICE)
