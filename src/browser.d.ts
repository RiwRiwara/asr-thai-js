import type { ASR, ModelName } from "./index.js";
export * from "./index.js";
export interface BrowserOptions {
  model?: ModelName;
  /** URL of the folder that holds the model folders. Default "models/". */
  modelBaseUrl?: string;
  /** WASM threads, used only when the page is cross-origin isolated. */
  threads?: number;
  /** Cache API bucket for the model files; false to skip caching. */
  cacheName?: string | false;
  onProgress?: (loaded: number, total: number, file: string) => void;
}
export declare function isAppleMobile(): boolean;
export declare function createThaiASR(options?: BrowserOptions): Promise<ASR & { model: ModelName }>;
export declare function readAudioBlob(blob: Blob | ArrayBuffer): Promise<Float32Array>;
