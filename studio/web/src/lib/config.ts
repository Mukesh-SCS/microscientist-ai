/** Environment-specific Studio configuration (GitHub Pages + local/connected backends). */

const rawBase = (import.meta.env.BASE_URL || "/").replace(/\/?$/, "/");

export const APP_BASE = rawBase;

/** Empty string = same-origin (Vite proxy or connected reverse proxy). Absolute HTTPS URL for remote API. */
export const API_BASE = String(import.meta.env.VITE_API_BASE || "").replace(/\/$/, "");

/**
 * Public demo mode: no FastAPI / Claude / private data.
 * Enabled explicitly by the Pages build or VITE_DEMO_MODE=true.
 */
export const DEMO_MODE: boolean = (() => {
  const flag = String(import.meta.env.VITE_DEMO_MODE || "").toLowerCase();
  if (flag === "true" || flag === "1") return true;
  if (flag === "false" || flag === "0") return false;
  return false;
})();

export function apiUrl(path: string): string {
  if (path.startsWith("http://") || path.startsWith("https://")) return path;
  const p = path.startsWith("/") ? path : `/${path}`;
  if (!API_BASE) return p;
  return `${API_BASE}${p}`;
}

export function assetUrl(path: string): string {
  const p = path.replace(/^\//, "");
  return `${APP_BASE}${p}`;
}
