/** Browser WASM ONNX: encode vs reconstruct separately (Chromium + Firefox). */
import { chromium, firefox } from "../studio/web/node_modules/playwright/index.mjs";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const BASE = process.env.PREVIEW_URL || "http://127.0.0.1:4173/microscientist-ai/";
const OUT = path.join(ROOT, "results", "browser_validation", "onnx_recon.json");

async function clickNamed(page, needle) {
  const buttons = page.getByRole("button");
  const n = await buttons.count();
  for (let i = 0; i < n; i++) {
    const t = (await buttons.nth(i).innerText()).toLowerCase().replace(/\s+/g, " ").trim();
    if (t.includes(needle)) {
      await buttons.nth(i).click();
      return t;
    }
  }
  return null;
}

async function scrapeOnnx(page) {
  const pre = page.locator("pre").filter({ hasText: "vs_recorded_embedding_max_abs" });
  const text = (await pre.count()) ? await pre.first().innerText() : "";
  let parsed = null;
  try {
    parsed = text ? JSON.parse(text) : null;
  } catch {
    parsed = null;
  }
  const canvas = page.locator('canvas[aria-label="Browser-computed SE reconstruction"]');
  const hasCanvas = (await canvas.count()) > 0 && (await canvas.first().isVisible().catch(() => false));
  const body = await page.locator("body").innerText();
  return {
    parsed,
    hasCanvas,
    bodyHasExperimental: /experimental/i.test(body),
  };
}

async function runBrowser(browserType, name) {
  const browser = await browserType.launch({ headless: true });
  const page = await browser.newPage();
  const apiHits = [];
  page.on("request", (req) => {
    const u = req.url();
    if (/127\.0\.0\.1:8000|localhost:8000/.test(u)) apiHits.push(u);
  });

  await page.goto(new URL("discovery", BASE).toString(), { waitUntil: "networkidle", timeout: 120000 });
  await page.waitForTimeout(800);

  const encodeClicked = await clickNamed(page, "encode patch");
  await page.waitForTimeout(8000);
  const encode = await scrapeOnnx(page);
  await page.screenshot({
    path: path.join(ROOT, "results", "browser_validation", `${name}_onnx_encode.png`),
    fullPage: true,
  });

  const reconClicked = await clickNamed(page, "reconstruct patch");
  await page.waitForTimeout(14000);
  const recon = await scrapeOnnx(page);
  await page.screenshot({
    path: path.join(ROOT, "results", "browser_validation", `${name}_onnx_recon.png`),
    fullPage: true,
  });

  await browser.close();

  const encodeMax = encode.parsed?.vs_recorded_embedding_max_abs;
  const reconMax = recon.parsed?.vs_recorded_embedding_max_abs;
  const encodeOk =
    Boolean(encodeClicked) &&
    encode.parsed?.mode === "encode" &&
    typeof encodeMax === "number" &&
    encodeMax < 0.05 &&
    !encode.hasCanvas &&
    encode.bodyHasExperimental;
  const reconOk =
    Boolean(reconClicked) &&
    recon.parsed?.mode === "reconstruct" &&
    typeof reconMax === "number" &&
    reconMax < 0.05 &&
    recon.hasCanvas &&
    Number(recon.parsed?.recon_se_len) === 4096 &&
    recon.bodyHasExperimental;

  return {
    browser: name,
    apiHits: apiHits.length,
    encode: {
      clicked: encodeClicked,
      mode: encode.parsed?.mode ?? null,
      max_abs: encodeMax ?? null,
      canvas: encode.hasCanvas,
      ok: encodeOk,
    },
    reconstruct: {
      clicked: reconClicked,
      mode: recon.parsed?.mode ?? null,
      max_abs: reconMax ?? null,
      canvas: recon.hasCanvas,
      recon_se_len: recon.parsed?.recon_se_len ?? null,
      ok: reconOk,
    },
    ok: encodeOk && reconOk && apiHits.length === 0,
  };
}

fs.mkdirSync(path.dirname(OUT), { recursive: true });
const results = [];
results.push(await runBrowser(chromium, "chromium"));
results.push(await runBrowser(firefox, "firefox"));
const out = { ok: results.every((r) => r.ok), browsers: results };
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
process.exit(out.ok ? 0 : 2);
