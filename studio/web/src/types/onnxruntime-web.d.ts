declare module "onnxruntime-web" {
  export class Tensor {
    constructor(type: string, data: Float32Array | number[], dims: number[]);
    readonly data: Float32Array | number[];
  }
  export class InferenceSession {
    static create(
      path: string | ArrayBuffer | Uint8Array,
      options?: { executionProviders?: string[] },
    ): Promise<InferenceSession>;
    run(feeds: Record<string, Tensor>): Promise<Record<string, Tensor>>;
  }
  export const env: {
    wasm: {
      wasmPaths: string;
      numThreads: number;
      proxy: boolean;
    };
  };
}
