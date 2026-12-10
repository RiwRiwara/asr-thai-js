export type ModelName = "typhoon-mini" | "typhoon-lite" | "paxa" | "paxa-int4";
export declare const SAMPLE_RATE: 16000;
export declare const MODELS: Record<ModelName, { kind: "typhoon" | "paxa"; dir: string; file?: string; mb: number; bundled: boolean }>;

/** A recognised piece: a sub-word for Typhoon, a syllable for Paxa. Times in seconds. */
export interface Token { text: string; start: number; end: number }
export interface Cue { start: number; end: number; text: string }
export interface Result { text: string; tokens: Token[]; ms: { mel: number; run: number } }

export interface ASR {
  readonly name: string;
  /** 16 kHz mono samples in -1..1 */
  transcribe(pcm16k: Float32Array): Promise<Result>;
  release(): void;
}
export declare class TyphoonCTC implements ASR { readonly name: string; transcribe(pcm16k: Float32Array): Promise<Result>; release(): void }
export declare class PaxaASR implements ASR { readonly name: string; transcribe(pcm16k: Float32Array): Promise<Result>; release(): void }

export interface LoadOptions {
  /** onnxruntime-web / onnxruntime-node module */
  ort: any;
  loadFile(path: string, kind: "text" | "bytes"): Promise<string | Uint8Array>;
  executionProviders?: string[];
  sessionOptions?: object;
}
export declare function loadModel(name: ModelName, options: LoadOptions): Promise<ASR>;
export declare function melFeatures(samples: Float32Array): { data: Float32Array; T: number; len: number };
export declare function to16k(samples: Float32Array, rate: number): Float32Array;
export declare function decodeWav(bytes: ArrayBuffer | Uint8Array): Float32Array;

export interface CueOptions { gap?: number; maxChars?: number; maxDuration?: number }
export declare function toCues(tokens: Token[], options?: CueOptions): Cue[];
export declare function toSrt(result: Result | Token[], options?: CueOptions): string;
export declare function toVtt(result: Result | Token[], options?: CueOptions): string;
