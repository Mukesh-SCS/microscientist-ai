import { API_BASE, DEMO_MODE, apiUrl } from "./config";
import { demoAssetForApiPath, handleDemoRequest } from "../demo/router";
import { judgeAuthHeaders, pathNeedsJudgeAuth } from "./judgeAuth";

/**
 * Studio network helper.
 * - Demo mode: serve recorded synthetic artifacts / ONNX in-browser (no backend).
 * - Connected mode: call API_BASE or same-origin /api (local FastAPI / secured remote).
 *
 * In DEMO_MODE this never issues requests to localhost backends and never attaches judge auth.
 */
export async function studioFetch(path: string, init?: RequestInit): Promise<Response> {
  const asset = demoAssetForApiPath(path);
  if (DEMO_MODE && asset && (!init?.method || init.method.toUpperCase() === "GET")) {
    if (path.startsWith("/api/preview/") || path.startsWith("/api/figures/")) {
      return fetch(asset, { method: "GET" });
    }
  }

  if (DEMO_MODE && path.startsWith("/api/")) {
    // Pages build: never send Claude / judge credentials or hit a remote Claude backend.
    const res = await handleDemoRequest(path, init);
    if (res) return res;
    return new Response(
      JSON.stringify({
        status: "demo_unavailable",
        path,
        demo: true,
        message: "Unhandled demo API path — no FastAPI fallback in public demo mode",
      }),
      { status: 503, headers: { "Content-Type": "application/json" } },
    );
  }

  // Connected mode only — never used when DEMO_MODE is true
  if (DEMO_MODE) {
    throw new Error("DEMO_MODE blocked non-API network path");
  }

  const url = apiUrl(path);
  // Guard: refuse accidental plaintext localhost API when a remote HTTPS base is expected
  if (API_BASE.startsWith("https://") && (url.startsWith("http://127.") || url.startsWith("http://localhost"))) {
    throw new Error("Refusing localhost API while VITE_API_BASE is HTTPS");
  }

  const headers = new Headers(init?.headers || undefined);
  if (pathNeedsJudgeAuth(path)) {
    const auth = judgeAuthHeaders();
    if (auth.Authorization && !headers.has("Authorization")) {
      headers.set("Authorization", auth.Authorization);
    }
  }

  // Connected failures must never silently become synthetic scientific results.
  return fetch(url, { ...init, headers });
}

/** Rewrite preview and figure paths only in explicit demo mode. */
export function mediaUrl(path: string): string {
  if (DEMO_MODE) return demoAssetForApiPath(path) ?? "data:,";
  return apiUrl(path);
}
