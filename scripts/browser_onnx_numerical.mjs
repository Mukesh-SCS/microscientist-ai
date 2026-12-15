/** Browser WASM ONNX numerical check vs recorded embedding (Chromium). */
import { chromium } from "../studio/web/node_modules/playwright/index.mjs";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const BASE = process.env.PREVIEW_URL || "http://127.0.0.1:4173/microscientist-ai/";
const OUT = path.join(ROOT, "results", "browser_validation", "onnx_numerical.json");

const browser = await chromium.launch({ headless: true });
const page = await browser.newPage();
await page.goto(BASE, { waitUntil: "networkidle", timeout: 120000 });

const result = await page.evaluate(async (base) => {
  const asset = (p) => new URL(p.replace(/^\//, ""), base).toString();
  const cfg = await (await fetch(asset("models/model_config.json"))).json();
  const meta = await (await fetch(asset("demo/specimens/synth_relief/specimen.json"))).json();
  const patch = meta.onnx_patch;
  const xBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.x}`))).arrayBuffer();
  const aBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.avail}`))).arrayBuffer();
  const x = new Float32Array(new Float16Array(xBuf));
  const avail = new Float32Array(aBuf);

  // Load ORT from pages bundle via dynamic script if global missing
  if (!globalThis.ort) {
    // Use the app's own demo inference path through fetch to /api/demo/onnx/infer via in-page fetch
    // which is handled by demo router only in DEMO_MODE SPA — call through window if exposed.
  }

  // Drive UI Discovery ONNX instead if available; else run ort-wasm from public
  const ortUrl = asset("ort/ort-wasm-simd-threaded.wasm");
  // Import onnxruntime-web from CDN is blocked; use page's bundled module by navigating discovery
  return {
    cfg_status: cfg.scientific_status,
    x_len: x.length,
    avail: Array.from(avail),
    recorded_len: (patch.recorded_embedding || []).length,
    ort_wasm_url: ortUrl,
    note: "raw tensors loaded in browser; inference via discovery UI click in companion test",
  };
}, BASE);

// Companion: click discovery infer and scrape max abs
await page.goto(new URL("discovery", BASE).toString(), { waitUntil: "networkidle", timeout: 120000 });
await page.waitForTimeout(1000);
const buttons = page.getByRole("button");
const n = await buttons.count();
let clicked = null;
for (let i = 0; i < n; i++) {
  const t = (await buttons.nth(i).innerText()).toLowerCase();
  if (t.includes("infer") || t.includes("onnx") || t.includes("reconstruct") || t.includes("encode") || t.includes("run")) {
    await buttons.nth(i).click();
    clicked = t;
    break;
  }
}
await page.waitForTimeout(6000);
const body = await page.locator("body").innerText();
const maxAbs = body.match(/max[_\s-]?abs[^0-9\n]*([0-9.eE+-]+)/i);
const backend = body.match(/backend[:\s]+([A-Za-z0-9_-]+)/i);
await page.screenshot({ path: path.join(ROOT, "results", "browser_validation", "chromium_onnx_infer.png"), fullPage: true });

const out = {
  browser: "chromium",
  tensors: result,
  ui: {
    clicked,
    max_abs_vs_recorded: maxAbs ? Number(maxAbs[1]) : null,
    backend: backend ? backend[1] : null,
    experimental_labeled: /experimental/i.test(body),
    body_snippet: body.slice(0, 1500),
  },
  pass:
    maxAbs != null &&
    Number(maxAbs[1]) < 0.05 &&
    /experimental/i.test(body),
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
await browser.close();
process.exit(out.pass ? 0 : 2);
