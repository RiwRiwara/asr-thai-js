# asr-thai-js

**Thai speech-to-text in JavaScript — in the browser (WebAssembly) and in Node, with subtitles.**<br>
**Paxa PoopeyASR-50M** (default, most accurate here) and Typhoon ASR Edge (small, ships in the package) on ONNX Runtime · no server, no API key · audio never leaves the device

**[Try the live demo](https://huggingface.co/spaces/Riwara26/asr-thai-js-demo)** (runs in your browser, nothing is uploaded) · [ภาษาไทย](#ภาษาไทย)

> Unofficial: not affiliated with SCB 10X (Typhoon) or Paxa Labs. Status: 0.1.2, tested in Node and in headless Chrome (Paxa and Typhoon); not yet tested on iOS Safari.

## Models

| Name | Model | Size | In the package |
|---|---|---|---|
| **`paxa` (default)** | **Paxa PoopeyASR-50M, int8** | 58 MB | no (download, see below) |
| `paxa-int4` | Paxa PoopeyASR-50M, int4 | 39 MB | no |
| `typhoon-mini` | Typhoon ASR Edge, int4 | 21 MB | yes (fallback) |
| `typhoon-lite` | Typhoon ASR Edge, int8 | 33 MB | no |

**Why Paxa first:** on 458 synthetic Thai banking clips (optimistic: clean speech) Paxa int8 read more intents correctly than
Typhoon (90.0 vs 88.6 with the same NLU), and it spells proper nouns better (e.g. "บิล" where Typhoon-mini wrote "บิน").
Syllable times are 20 ms. `paxa-int4` is smaller but misses more proper nouns; test on your own audio before choosing.

**Getting Paxa:** nothing to do. On first use the package downloads the three small files it needs (58 MB for int8) from
[`Riwara26/paxa-poopeyasr-50m-onnx`](https://huggingface.co/Riwara26/paxa-poopeyasr-50m-onnx) to `~/.cache/asr-thai-js/models/`
and reuses them afterwards. They are not inside the npm package. If you pass `modelDir`, set `ASR_THAI_OFFLINE=1`, or the download fails,
nothing is downloaded: the default then falls back to `typhoon-mini` with a note on stderr, while asking for `model: "paxa"` by name throws.
To use your own copy, point `ASR_THAI_MODEL_DIR` (or `modelDir`) at a folder that holds `paxa-poopeyasr-50m/`.
The Paxa ONNX files are an unofficial conversion of the original under the same licence (CC BY-SA 4.0), see [NOTICE](NOTICE).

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

const asr = await createThaiASR();                         // Paxa int8 if found, else typhoon-mini (shipped)
const result = await asr.transcribe(await readAudioFile("clip.wav"));
result.text;     // "เช็คข้อมูลบัตรเครดิตทั้งหมดของฉัน"
result.tokens;   // [{ text, start, end }] in seconds: sub-words (Typhoon) or syllables (Paxa)
toSrt(result);   // SubRip subtitles; toVtt() for WebVTT
```

Choose a model: `createThaiASR({ model: "paxa-int4", modelDir: "./models" })` where `./models` holds the model folder(s).
`--model paxa-int4 --model-dir ./models` on the command line.

## Browser

```bash
npm install asr-thai-js onnxruntime-web
```

Paxa is fetched from Hugging Face by default (it allows cross-origin requests; set `paxaBaseUrl` to host it yourself). To use Typhoon,
serve the model folder from your site (copy `node_modules/asr-thai-js/models/` to `public/models/`) and pass `modelBaseUrl`:

```js
import { createThaiASR, readAudioBlob } from "asr-thai-js/browser";

const asr = await createThaiASR();                                   // Paxa int8 from Hugging Face, cached by the browser
// const asr = await createThaiASR({ model: "typhoon-mini", modelBaseUrl: "/models/" });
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

- โมเดลเริ่มต้นคือ **Paxa PoopeyASR-50M (int8, 58 MB)** แม่นที่สุดในชุดทดสอบของเรา และไม่ได้อยู่ในแพ็กเกจ ครั้งแรกที่ใช้จะดาวน์โหลดไฟล์ที่จำเป็นจาก Hugging Face (`Riwara26/paxa-poopeyasr-50m-onnx`) มาเก็บใน `~/.cache/asr-thai-js/models/` แล้วใช้ซ้ำ (ปิดการดาวน์โหลดด้วย `ASR_THAI_OFFLINE=1`)
- ถ้ายังไม่มีไฟล์ Paxa ระบบจะใช้ Typhoon ASR Edge ขนาดเล็ก (21 MB ที่มากับแพ็กเกจ) แทน และแจ้งเตือนใน stderr
- ไฟล์ WAV อ่านได้ทันที ไฟล์ mp3, m4a และอื่นๆ ต้องติดตั้ง ffmpeg
- โมเดลเป็น CC BY-SA 4.0 ต้องให้เครดิตและแชร์ต่อภายใต้ไลเซนส์เดียวกัน (ดู NOTICE)
