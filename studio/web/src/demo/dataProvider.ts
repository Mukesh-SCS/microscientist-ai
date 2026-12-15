/**
 * Browser-side synthetic data provider for public demo mode.
 * Loads approved assets under public/demo/ — no FastAPI / GPU / Claude.
 */
import { assetUrl } from "../lib/config";

export type SpecimenMeta = {
  id: string;
  label: string;
  theme: string;
  seed: number;
  scenario: string;
  synthetic: boolean;
  has_bsd: boolean;
  has_afm: boolean;
  shape: number[];
  pitch_um: number;
  registration: string;
  channels: string[];
  previews: Record<string, string>;
  locked_targets: string;
  adaptive_replay: string;
  onnx_patch: {
    cy: number;
    cx: number;
    r0: number;
    c0: number;
    patch_px: number;
    x: string;
    avail: string;
    recon?: string | null;
    channel_order: string[];
    recorded_embedding?: number[] | null;
    recorded_recon_shape?: number[] | null;
    recon_preview?: string | null;
  };
  note: string;
};

type Catalog = {
  synthetic: boolean;
  specimens: SpecimenMeta[];
  results: string;
  limitations: string[];
};

let catalogCache: Catalog | null = null;
const specimenCache = new Map<string, SpecimenMeta>();
const jsonCache = new Map<string, unknown>();

export async function loadCatalog(): Promise<Catalog> {
  if (catalogCache) return catalogCache;
  const r = await fetch(assetUrl("demo/catalog.json"));
  if (!r.ok) throw new Error(`catalog.json HTTP ${r.status}`);
  catalogCache = await r.json();
  return catalogCache!;
}

export async function listSpecimens(): Promise<SpecimenMeta[]> {
  const cat = await loadCatalog();
  return cat.specimens;
}

export async function getSpecimen(id: string): Promise<SpecimenMeta> {
  if (specimenCache.has(id)) return specimenCache.get(id)!;
  const r = await fetch(assetUrl(`demo/specimens/${id}/specimen.json`));
  if (!r.ok) throw new Error(`specimen ${id} HTTP ${r.status}`);
  const meta = (await r.json()) as SpecimenMeta;
  specimenCache.set(id, meta);
  return meta;
}

export async function loadJsonAsset<T = unknown>(specimenId: string, relative: string): Promise<T> {
  const key = `${specimenId}/${relative}`;
  if (jsonCache.has(key)) return jsonCache.get(key) as T;
  const r = await fetch(assetUrl(`demo/specimens/${specimenId}/${relative}`));
  if (!r.ok) throw new Error(`${key} HTTP ${r.status}`);
  const data = await r.json();
  jsonCache.set(key, data);
  return data as T;
}

export async function loadResultsSummary(): Promise<Record<string, unknown>> {
  const r = await fetch(assetUrl("demo/results/summary.json"));
  if (!r.ok) throw new Error(`results summary HTTP ${r.status}`);
  return r.json();
}

export function specimenPreviewUrl(specimenId: string, channel: string): string {
  return assetUrl(`demo/specimens/${specimenId}/previews/${channel}.png`);
}

export function specimenAssetUrl(specimenId: string, relative: string): string {
  return assetUrl(`demo/specimens/${specimenId}/${relative}`);
}

/** Map Studio field IDs onto public demo specimens. Never silently remaps unknowns. */
export function resolveDemoSpecimenId(fieldId: string): string {
  const map: Record<string, string> = {
    synthetic_demo: "synth_relief",
    synth_relief: "synth_relief",
    synth_composition: "synth_composition",
    synth_mixed: "synth_mixed",
    synth_noise: "synth_noise",
    synth_missing_bsd: "synth_missing_bsd",
    synth_partial_afm: "synth_partial_afm",
  };
  if (!(fieldId in map)) {
    throw new Error(`unknown_demo_field:${fieldId}`);
  }
  return map[fieldId];
}

export function tryResolveDemoSpecimenId(fieldId: string): string | null {
  try {
    return resolveDemoSpecimenId(fieldId);
  } catch {
    return null;
  }
}
