/** Browser WASM ONNX numerical validation via the bundled app inference path (no CDN).

Compares encoder embeddings and reconstruction tensors against recorded float16 references
for all six synthetic specimens in Chromium and Firefox with external network blocked.
*/
import { chromium, firefox } from "../studio/web/node_modules/playwright/index.mjs";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { createServer } from "node:http";
import { spawn } from "node:child_process";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const WEB = path.join(ROOT, "studio", "web");
const OUT = path.join(ROOT, "results", "browser_validation", "onnx_numerical.json");
const BASE = process.env.PREVIEW_URL || "http://127.0.0.1:4173/microscientist-ai/";
// float16 reference storage → slightly looser than float32 export tolerance
const ATOL = Number(process.env.ONNX_ATOL || "2e-3");
const RTOL = Number(process.env.ONNX_RTOL || "2e-3");
const SPECIMENS = [
  "synth_relief",
  "synth_composition",
  "synth_mixed",
  "synth_noise",
  "synth_missing_bsd",
  "synth_partial_afm",
];

async function runBrowser(browserType, name) {
  const browser = await browserType.launch({ headless: true });
  const context = await browser.newContext();
  // Block all external network — allow only the local preview origin
  await context.route("**/*", (route) => {
    const u = route.request().url();
    if (u.startsWith(BASE) && !new URL(u).pathname.includes("/api/")) return route.continue();
    return route.abort();
  });
  const page = await context.newPage();
  const apiHits = [];
  page.on("request", (req) => {
    const u = req.url();
    if (/^https?:/.test(u) && (!u.startsWith(BASE) || new URL(u).pathname.includes("/api/"))) apiHits.push(u);
  });

  await page.goto(new URL("discovery", BASE).toString(), { waitUntil: "networkidle", timeout: 180000 });

  // Pages handles inference in studioFetch, never through an HTTP endpoint.
  const specimens = [];
  for (const sid of SPECIMENS) {
    const field = sid === "synth_relief" ? "synthetic_demo" : sid;
    await page.locator("select").first().selectOption(field);
    async function infer(mode) {
      await page.getByRole("button", { name: mode === "encode" ? /encode patch/i : /reconstruct patch/i }).click();
      const output = page.locator("pre").filter({ hasText: '"mode": "' + mode + '"' })
        .filter({ hasText: '"specimen": "' + field + '"' });
      await output.waitFor({ timeout: 90000 });
      return JSON.parse(await output.innerText());
    }
    const enc = await infer("encode");
    const recon = await infer("reconstruct");
    const embMax = enc.vs_recorded_embedding_max_abs;
    const reconMax = recon.vs_recorded_recon_max_abs;
    const pass = [enc, recon].every(x => x.status === "ok" && x.backend === "wasm" && x.recorded === false)
      && [embMax, reconMax].every(v => Number.isFinite(v) && v <= ATOL + RTOL)
      && recon.recon_tensor_pass === true && recon.recon_tensor_len === 5 * 64 * 64;
    specimens.push({ specimen: sid, encoder_vs_recorded_max_abs: embMax,
      reconstruction_vs_recorded_max_abs: reconMax, recon_tensor_len: recon.recon_tensor_len,
      embedding_len: enc.embedding_dim, pass, note: recon.note });
  }
  const result = { status: "ok", atol: ATOL, rtol: RTOL, specimens,
    pass: specimens.every(s => s.pass), execution_provider: "wasm",
    used_bundled_app_inference: true, external_cdn: false };

  await page.screenshot({
    path: path.join(ROOT, "results", "browser_validation", `${name}_onnx_numerical.png`),
    fullPage: true,
  });
  await browser.close();
  const pass = Boolean(result?.pass) && apiHits.length === 0;
  return { browser: name, apiHits, external_blocked: apiHits.length === 0, result, pass };
}

// Ensure preview is up if PREVIEW_URL not externally provided
let previewProc = null;
async function ensurePreview() {
  if (process.env.PREVIEW_URL) return;
  // Assume `npm run build:pages` already done; start preview
  previewProc = spawn(
    process.platform === "win32" ? "npm.cmd" : "npm",
    ["run", "preview:pages", "--", "--host", "127.0.0.1", "--port", "4173"],
    { cwd: WEB, stdio: "ignore", shell: true },
  );
  // Wait for port
  for (let i = 0; i < 60; i++) {
    try {
      const r = await fetch(BASE);
      if (r.ok || r.status === 200 || r.status === 304) return;
    } catch {
      /* retry */
    }
    await new Promise((r) => setTimeout(r, 1000));
  }
  throw new Error("preview server did not become ready");
}

await ensurePreview();
const chromiumResult = await runBrowser(chromium, "chromium");
let firefoxResult = null;
try {
  firefoxResult = await runBrowser(firefox, "firefox");
} catch (e) {
  firefoxResult = { browser: "firefox", pass: false, error: String(e) };
}
if (previewProc) {
  try {
    previewProc.kill();
  } catch {
    /* ignore */
  }
}

const out = {
  atol: ATOL,
  rtol: RTOL,
  specimens: SPECIMENS,
  chromium: chromiumResult,
  firefox: firefoxResult,
  pass: Boolean(chromiumResult.pass) && Boolean(firefoxResult?.pass),
  note: "Bundled app ONNX inference vs recorded float16 references — no CDN; canvas presence is not proof.",
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
if (!out.pass) process.exit(1);
