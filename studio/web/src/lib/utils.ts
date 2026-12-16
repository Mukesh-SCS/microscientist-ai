import { clsx, type ClassValue } from "clsx";
import { twMerge } from "tailwind-merge";
import { studioFetch } from "./studioFetch";

export function cn(...inputs: ClassValue[]) {
  return twMerge(clsx(inputs));
}

/** Turn raw fetch/API failure text into a short banner-safe message. */
export function shortApiError(raw: string, fallback = "Request failed"): string {
  const text = (raw || "").trim();
  if (!text) return fallback;
  try {
    const j = JSON.parse(text) as Record<string, unknown>;
    if (j?.backend_unreachable) {
      return "API unreachable — confirm Studio backend is running (port 8000).";
    }
    if (j?.detail) return fallback + ". Refresh Studio and check the selected session.";
    if (typeof j?.message === "string" && j.message) return j.message;
    if (typeof j?.reason === "string" && j.reason) return j.reason;
    if (typeof j?.status === "string" && j.status === "demo_unavailable") {
      return "Demo API path unavailable.";
    }
  } catch {
    if (/^[<{[]/.test(text)) return fallback;
  }
  if (text.length > 240) return `${text.slice(0, 240)}…`;
  return text;
}

export async function api<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await studioFetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(shortApiError(text || res.statusText));
  }
  return res.json() as Promise<T>;
}
