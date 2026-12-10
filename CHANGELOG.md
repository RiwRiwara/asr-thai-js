# Changelog

## 0.1.2

- Paxa files are downloaded on first use from the Hugging Face repo Riwara26/paxa-poopeyasr-50m-onnx into ~/.cache/asr-thai-js/models
  (`ASR_THAI_MODEL_URL` to change the source, `ASR_THAI_OFFLINE=1` to forbid). Browser: `paxaBaseUrl` (default: that repo).
- README and NOTICE: credit, change notes and licence for the Paxa conversion.

## 0.1.1

- Default model is now `paxa` (Paxa PoopeyASR-50M int8). Model folders are searched in `$ASR_THAI_MODEL_DIR`, `~/.cache/asr-thai-js/models`, then the package's `models/`.
  When Paxa is not found and no model is named, `typhoon-mini` (shipped) is used with a note on stderr (browser: `console.warn`).
- README leads with Paxa.

## 0.1.0

First version.

- `createThaiASR()` for the browser (`asr-thai-js/browser`, onnxruntime-web WASM, Cache API) and Node (`asr-thai-js/node`,
  onnxruntime-node or the WASM build).
- Models: Typhoon ASR Edge small (shipped), Typhoon ASR Edge medium, Paxa PoopeyASR-50M int8 / int4 (not shipped).
- Token / syllable times; `toSrt()`, `toVtt()`.
- Command line: `asr-thai-js <audio files or folders>` with `--srt`, `--vtt`, `--json`, `--out`, `--model`.
