/**
 * Browser MicroEncoder ONNX inference (WASM; optional WebGPU if available).
 * Experimental research model — classical methods remain scientific defaults.
 * Loaded on demand so the initial Pages bundle stays lean.
 */
import { assetUrl } from "../lib/config";

export type ModelConfig = {
  architecture: { embed_dim: number; in_channels: number; param_count: number };
  input: {
    patch_px: number;
    channel_order: string[];
    normalization: { channel_stats: Record<string, { median: number; scale: number }> };
  };
  files: { encoder_onnx: string; reconstruction_onnx: string };
  scientific_status: string;
  claim: string;
  limitations: string[];
  hashes: Record<string, string>;
};

type OrtModule = {
  InferenceSession: {
    create: (
      path: string,
      options?: { executionProviders?: string[] },
    ) => Promise<{ run: (feeds: Record<string, unknown>) => Promise<Record<string, { data: Float32Array }>> }>;
  };
  Tensor: new (type: string, data: Float32Array, dims: number[]) => unknown;
  env: { wasm: { wasmPaths: string; numThreads: number; proxy: boolean } };
};

let ortPromise: Promise<OrtModule> | null = null;
let configPromise: Promise<ModelConfig> | null = null;
let encoderSession: Awaited<ReturnType<OrtModule["InferenceSession"]["create"]>> | null = null;
let reconSession: Awaited<ReturnType<OrtModule["InferenceSession"]["create"]>> | null = null;
const backendUsed = "wasm";

async function loadOrt(): Promise<OrtModule> {
  if (!ortPromise) {
    ortPromise = import("onnxruntime-web").then((m) => m as unknown as OrtModule);
  }
  return ortPromise;
}

function configureOrt(ort: OrtModule) {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
}

export async function loadModelConfig(): Promise<ModelConfig> {
  if (!configPromise) {
    configPromise = fetch(assetUrl("models/model_config.json")).then(async (r) => {
      if (!r.ok) throw new Error(`model_config.json HTTP ${r.status}`);
      return r.json();
    });
  }
  return configPromise;
}

async function createSession(modelUrl: string) {
  const ort = await loadOrt();
  configureOrt(ort);
  return ort.InferenceSession.create(modelUrl, { executionProviders: ["wasm"] });
}

export async function ensureEncoder() {
  if (encoderSession) return encoderSession;
  const cfg = await loadModelConfig();
  encoderSession = await createSession(assetUrl(`models/${cfg.files.encoder_onnx}`));
  return encoderSession;
}

export async function ensureRecon() {
  if (reconSession) return reconSession;
  const cfg = await loadModelConfig();
  reconSession = await createSession(assetUrl(`models/${cfg.files.reconstruction_onnx}`));
  return reconSession;
}

export function getInferenceBackend(): string {
  return backendUsed;
}

export async function fetchF16Array(url: string, length: number): Promise<Float32Array> {
  const buf = await fetch(url).then((r) => {
    if (!r.ok) throw new Error(`fetch ${url} → ${r.status}`);
    return r.arrayBuffer();
  });
  const u16 = new Uint16Array(buf);
  if (u16.length !== length) throw new Error(`Invalid f16 length ${u16.length}, expected ${length}`);
  const out = new Float32Array(length);
  for (let i = 0; i < length; i++) out[i] = f16ToF32(u16[i]);
  return out;
}

export async function fetchF32Array(url: string, length: number): Promise<Float32Array> {
  const buf = await fetch(url).then((r) => {
    if (!r.ok) throw new Error(`fetch ${url} → ${r.status}`);
    return r.arrayBuffer();
  });
  if (buf.byteLength !== length * 4) throw new Error("Invalid f32 input length");
  return new Float32Array(buf);
}

function f16ToF32(h: number): number {
  const s = (h & 0x8000) >> 15;
  const e = (h & 0x7c00) >> 10;
  const f = h & 0x03ff;
  if (e === 0) return (s ? -1 : 1) * Math.pow(2, -14) * (f / Math.pow(2, 10));
  if (e === 0x1f) return f ? NaN : s ? -Infinity : Infinity;
  return (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / Math.pow(2, 10));
}

export type EncodeResult = {
  embedding: Float32Array;
  backend: string;
  recorded: false;
  experimental: true;
};

export async function encodePatch(x: Float32Array, avail: Float32Array, patchPx = 64, channels = 5): Promise<EncodeResult> {
  const ort = await loadOrt();
  const session = await ensureEncoder();
  const xTensor = new ort.Tensor("float32", x, [1, channels, patchPx, patchPx]);
  const aTensor = new ort.Tensor("float32", avail, [1, channels]);
  const out = await session.run({ x: xTensor, avail: aTensor });
  const emb = out.embedding.data as Float32Array;
  return { embedding: new Float32Array(emb), backend: backendUsed, recorded: false, experimental: true };
}

export type ReconResult = {
  recon: Float32Array;
  embedding: Float32Array;
  backend: string;
  recorded: false;
  experimental: true;
};

export async function reconstructPatch(
  x: Float32Array,
  avail: Float32Array,
  mask?: Float32Array,
  patchPx = 64,
  channels = 5,
): Promise<ReconResult> {
  const ort = await loadOrt();
  const session = await ensureRecon();
  const m = mask ?? new Float32Array(patchPx * patchPx).fill(1);
  const xTensor = new ort.Tensor("float32", x, [1, channels, patchPx, patchPx]);
  const aTensor = new ort.Tensor("float32", avail, [1, channels]);
  const mTensor = new ort.Tensor("float32", m, [1, 1, patchPx, patchPx]);
  const out = await session.run({ x: xTensor, avail: aTensor, mask: mTensor });
  return {
    recon: new Float32Array(out.recon.data as Float32Array),
    embedding: new Float32Array(out.embedding.data as Float32Array),
    backend: backendUsed,
    recorded: false,
    experimental: true,
  };
}

export function maxAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let m = 0;
  if (a.length !== b.length) throw new Error("Output shape mismatch");
  const n = a.length;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(Number(a[i]) - Number(b[i]));
    if (!Number.isFinite(d)) throw new Error("Nonfinite model output");
    m = Math.max(m, d);
  }
  return m;
}

export function meanAbsDiff(a: ArrayLike<number>, b: ArrayLike<number>): number {
  if (a.length !== b.length) throw new Error("Output shape mismatch");
  let s = 0;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    const d = Math.abs(Number(a[i]) - Number(b[i]));
    if (!Number.isFinite(d)) throw new Error("Nonfinite model output");
    s += d;
  }
  return s / Math.max(1, n);
}

export type NumericalCompare = {
  max_abs: number;
  mean_abs: number;
  atol: number;
  rtol: number;
  pass: boolean;
  a_shape: number[];
  b_shape: number[];
  n: number;
};

/** Absolute/relative tolerance check for browser vs recorded reference tensors. */
export function compareTensors(
  a: ArrayLike<number>,
  b: ArrayLike<number>,
  opts?: { atol?: number; rtol?: number; aShape?: number[]; bShape?: number[] },
): NumericalCompare {
  const atol = opts?.atol ?? 1e-3;
  const rtol = opts?.rtol ?? 1e-3;
  const aShape = opts?.aShape ?? [a.length];
  const bShape = opts?.bShape ?? [b.length];
  const max_abs = maxAbsDiff(a, b);
  const mean_abs = meanAbsDiff(a, b);
  let pass = true;
  const n = a.length;
  for (let i = 0; i < n; i++) {
    const ai = Number(a[i]);
    const bi = Number(b[i]);
    const tol = atol + rtol * Math.abs(bi);
    if (Math.abs(ai - bi) > tol) {
      pass = false;
      break;
    }
  }
  return { max_abs, mean_abs, atol, rtol, pass, a_shape: aShape, b_shape: bShape, n };
}
