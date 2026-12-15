/** Restore path from GitHub Pages 404 redirect (?/path). */
export function consumeSpaRedirect(): void {
  const loc = window.location;
  if (!loc.search.startsWith("?/")) return;
  const base = import.meta.env.BASE_URL.replace(/\/$/, "") || "";
  const raw = loc.search.slice(2); // drop ?/
  const parts = raw.split("&");
  const path = "/" + decodeURIComponent(parts[0] || "");
  const search = parts.slice(1).join("&");
  const url = base + path + (search ? "?" + search : "") + loc.hash;
  window.history.replaceState(null, "", url);
}
