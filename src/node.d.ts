import type { ASR, ModelName } from "./index.js";
export * from "./index.js";
export declare const MODEL_DIR: string;
export interface NodeOptions { model?: ModelName; modelDir?: string; threads?: number; ort?: any }
export declare function createThaiASR(options?: NodeOptions): Promise<ASR & { model: ModelName; backend: string }>;
export declare function readAudioFile(file: string | Uint8Array): Promise<Float32Array>;
