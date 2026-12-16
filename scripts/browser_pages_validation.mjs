/**
 * Chromium + Firefox Pages-mode validation (no localhost FastAPI).
 * Starts nothing — expects preview already on PREVIEW_URL.
 */
import { chromium, firefox } from "../studio/web/node_modules/playwright/index.mjs";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const OUT = path.join(ROOT, "results", "browser_validation");
const BASE = process.env.PREVIEW_URL || "http://127.0.0.1:4173/microscientist-ai/";
fs.mkdirSync(OUT, { recursive: true });

const NAV = [
  ["/", "workspace"],
  ["/discovery", "discovery"],
  ["/planner", "planner"],
  ["/evaluate", "evaluate"],
  ["/replay", "replay"],
  ["/adaptive", "adaptive"],
  ["/scientist", "scientist"],
  ["/reports", "reports"],
  ["/settings", "settings"],
];

async function runBrowser(browserType, name) {
  const browser = await browserType.launch({ headless: true });
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 } });
  const page = await context.newPage();
  const apiHits = [];
  page.on("request", (req) => {
    const u = req.url();
    if (/^https?:/.test(u) && (!u.startsWith(BASE) || new URL(u).pathname.includes("/api/"))) apiHits.push(u);
  });

  const report = { browser: name, base: BASE, pages: [], onnx: null, specimens: [], apiHits: [], ok: true, errors: [] };

  await page.goto(BASE, { waitUntil: "networkidle", timeout: 120000 });
  await page.waitForTimeout(1500);
  await page.screenshot({ path: path.join(OUT, `${name}_home.png`), fullPage: true });

  // Collect specimen options
  const specimenSelect = page.locator("select").first();
  const options = await specimenSelect.locator("option").allTextContents().catch(() => []);
  report.specimens = options;

  for (const [route, label] of NAV) {
    const url = new URL(route.replace(/^\//, ""), BASE).toString();
    try {
      await page.goto(url, { waitUntil: "networkidle", timeout: 90000 });
      await page.waitForTimeout(800);
      const shot = path.join(OUT, `${name}_${label}.png`);
      await page.screenshot({ path: shot, fullPage: true });
      const bodyText = await page.locator("body").innerText();
      const hasErrorBanner = bodyText.includes("backend_unreachable") && bodyText.includes('"0":');
      report.pages.push({
        route,
        label,
        screenshot: shot,
        hasGiantJsonError: hasErrorBanner,
        chars: bodyText.length,
      });
      if (hasErrorBanner) {
        report.ok = false;
        report.errors.push(`${label}: giant JSON error banner`);
      }
    } catch (e) {
      report.ok = false;
      report.errors.push(`${label}: ${e.message}`);
    }
  }

  // Discovery ONNX if available
  try {
    await page.goto(new URL("discovery", BASE).toString(), { waitUntil: "networkidle", timeout: 90000 });
    const btn = page.getByRole("button", { name: /onnx|infer|reconstruct|encode/i }).first();
    if (await btn.count()) {
      await btn.click();
      await page.waitForTimeout(4000);
      const text = await page.locator("body").innerText();
      const m = text.match(/max[_\s-]?abs[^\d]*([\d.eE+-]+)/i);
      report.onnx = {
        clicked: true,
        maxAbsMention: m ? m[1] : null,
        experimental: /experimental/i.test(text),
        recorded: /recorded/i.test(text) && /onnx/i.test(text),
      };
      await page.screenshot({ path: path.join(OUT, `${name}_onnx.png`), fullPage: true });
    } else {
      report.onnx = { clicked: false, note: "No ONNX button found on discovery page" };
    }
  } catch (e) {
    report.onnx = { error: e.message };
  }

  // Missing BSD: select synth_missing_bsd if present
  try {
    await page.goto(BASE, { waitUntil: "networkidle", timeout: 90000 });
    const sel = page.locator("select").first();
    const vals = await sel.locator("option").evaluateAll((opts) => opts.map((o) => o.value));
    const missing = vals.find((v) => v.includes("missing_bsd"));
    if (missing) {
      await sel.selectOption(missing);
      await page.waitForTimeout(1200);
      const gmag = page.getByRole("button", { name: /^GMAG$/i });
      const disabled = (await gmag.count()) ? await gmag.isDisabled() : null;
      report.missingBsd = { selected: missing, gmagDisabled: disabled };
      await page.screenshot({ path: path.join(OUT, `${name}_missing_bsd.png`) });
    }
  } catch (e) {
    report.missingBsd = { error: e.message };
  }

  report.apiHits = apiHits;
  if (apiHits.length) {
    report.ok = false;
    report.errors.push(`Pages mode hit FastAPI: ${apiHits.slice(0, 5).join(", ")}`);
  }

  await browser.close();
  fs.writeFileSync(path.join(OUT, `${name}_report.json`), JSON.stringify(report, null, 2));
  return report;
}

const results = [];
results.push(await runBrowser(chromium, "chromium"));
results.push(await runBrowser(firefox, "firefox"));
const summary = {
  ok: results.every((r) => r.ok),
  browsers: results.map((r) => ({ browser: r.browser, ok: r.ok, errors: r.errors, onnx: r.onnx, apiHits: r.apiHits.length, pages: r.pages.length })),
};
fs.writeFileSync(path.join(OUT, "summary.json"), JSON.stringify(summary, null, 2));
console.log(JSON.stringify(summary, null, 2));
process.exit(summary.ok ? 0 : 1);
