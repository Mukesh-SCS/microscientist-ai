/**
 * In-memory judge access credential for connected Studio Claude unlock.
 * Never persisted to localStorage, URLs, or the bundle. DEMO_MODE must not use this.
 */
import { DEMO_MODE } from "./config";

let judgeBearer: string | null = null;

export function setJudgeAccessToken(token: string | null): void {
  if (DEMO_MODE) {
    judgeBearer = null;
    return;
  }
  const t = (token || "").trim();
  judgeBearer = t.length >= 16 ? t : null;
}

export function clearJudgeAccessToken(): void {
  judgeBearer = null;
}

export function getJudgeAccessToken(): string | null {
  if (DEMO_MODE) return null;
  return judgeBearer;
}

export function judgeAuthHeaders(): Record<string, string> {
  const t = getJudgeAccessToken();
  if (!t) return {};
  return { Authorization: `Bearer ${t}` };
}

/** Paths that may carry the judge bearer (same-origin agent API only). */
export function pathNeedsJudgeAuth(path: string): boolean {
  return (
    path.startsWith("/api/agent/") ||
    path.startsWith("/api/auth/") ||
    path.startsWith("/api/results/window-metrics?") ||
    path.startsWith("/api/replay/steps?") ||
    /^\/api\/preview\/[^/]+\/afm\?/.test(path)
  );
}
