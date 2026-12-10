# Changelog

## 0.1.0 — unreleased

First version.

- `createThaiASR()` for the browser (`asr-thai-js/browser`, onnxruntime-web WASM, Cache API) and Node (`asr-thai-js/node`,
  onnxruntime-node or the WASM build).
- Models: Typhoon ASR Edge small (shipped), Typhoon ASR Edge medium, Paxa PoopeyASR-50M int8 / int4 (not shipped).
- Token / syllable times; `toSrt()`, `toVtt()`.
- Command line: `asr-thai-js <audio files or folders>` with `--srt`, `--vtt`, `--json`, `--out`, `--model`.
