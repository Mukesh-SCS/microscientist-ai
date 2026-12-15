/** Browser WASM ONNX numerical check vs recorded embedding + recon self-consistency (Chromium + Firefox). */
import { chromium, firefox } from "../studio/web/node_modules/playwright/index.mjs";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const BASE = process.env.PREVIEW_URL || "http://127.0.0.1:4173/microscientist-ai/";
const OUT = path.join(ROOT, "results", "browser_validation", "onnx_numerical.json");
const ATOL = Number(process.env.ONNX_ATOL || "1e-3");
const RTOL = Number(process.env.ONNX_RTOL || "1e-3");

async function runBrowser(browserType, name) {
  const browser = await browserType.launch({ headless: true });
  const page = await browser.newPage();
  const apiHits = [];
  page.on("request", (req) => {
    const u = req.url();
    if (/anthropic|api\.claude|127\.0\.0\.1:8000|localhost:8000/i.test(u)) apiHits.push(u);
  });

  await page.goto(BASE, { waitUntil: "networkidle", timeout: 120000 });

  const result = await page.evaluate(
    async ({ base, atol, rtol }) => {
      const asset = (p) => new URL(p.replace(/^\//, ""), base).toString();
      const cfg = await (await fetch(asset("models/model_config.json"))).json();
      const meta = await (await fetch(asset("demo/specimens/synth_relief/specimen.json"))).json();
      const patch = meta.onnx_patch;
      const patchPx = patch.patch_px || 64;
      const channels = (patch.channel_order || []).length || 5;
      const xLen = channels * patchPx * patchPx;

      const xBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.x}`))).arrayBuffer();
      const aBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.avail}`))).arrayBuffer();
      const u16 = new Uint16Array(xBuf);
      const x = new Float32Array(u16.length);
      for (let i = 0; i < u16.length; i++) {
        const h = u16[i];
        const s = (h & 0x8000) >> 15;
        const e = (h & 0x7c00) >> 10;
        const f = h & 0x03ff;
        if (e === 0) x[i] = (s ? -1 : 1) * Math.pow(2, -14) * (f / 1024);
        else if (e === 0x1f) x[i] = f ? NaN : s ? -Infinity : Infinity;
        else x[i] = (s ? -1 : 1) * Math.pow(2, e - 15) * (1 + f / 1024);
      }
      const avail = new Float32Array(aBuf);
      const recorded = Float32Array.from(patch.recorded_embedding || []);

      // Load onnxruntime-web from the pages asset graph via dynamic import of the app chunk is hard;
      // use global ort if the discovery page injected it, else import from /assets if present.
      let ort = globalThis.ort;
      if (!ort) {
        // Try ESM import of onnxruntime-web from node_modules is unavailable in browser;
        // navigate is done by caller — here we only prepare tensors if ort missing.
        return {
          status: "ort_not_in_index",
          cfg_status: cfg.scientific_status,
          x_shape: [1, channels, patchPx, patchPx],
          x_len: x.length,
          expected_x_len: xLen,
          recorded_len: recorded.length,
          execution_provider: null,
        };
      }

      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      const enc = await ort.InferenceSession.create(asset(`models/${cfg.files.encoder_onnx}`), {
        executionProviders: ["wasm"],
      });
      const reconSess = await ort.InferenceSession.create(asset(`models/${cfg.files.reconstruction_onnx}`), {
        executionProviders: ["wasm"],
      });
      const xTensor = new ort.Tensor("float32", x, [1, channels, patchPx, patchPx]);
      const aTensor = new ort.Tensor("float32", avail, [1, channels]);
      const encOut = await enc.run({ x: xTensor, avail: aTensor });
      const emb = encOut.embedding.data;

      const maxAbs = (a, b) => {
        let m = 0;
        for (let i = 0; i < a.length; i++) m = Math.max(m, Math.abs(a[i] - b[i]));
        return m;
      };
      const meanAbs = (a, b) => {
        let s = 0;
        for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]);
        return s / a.length;
      };
      const withinTol = (a, b) => {
        for (let i = 0; i < a.length; i++) {
          if (Math.abs(a[i] - b[i]) > atol + rtol * Math.abs(b[i])) return false;
        }
        return true;
      };

      const embMax = maxAbs(emb, recorded);
      const embMean = meanAbs(emb, recorded);
      const embPass = emb.length === recorded.length && withinTol(emb, recorded);

      const mask = new Float32Array(patchPx * patchPx).fill(1);
      const mTensor = new ort.Tensor("float32", mask, [1, 1, patchPx, patchPx]);
      const reconOut = await reconSess.run({ x: xTensor, avail: aTensor, mask: mTensor });
      const recon = reconOut.recon.data;
      const reconEmb = reconOut.embedding.data;
      // Numerical reconstruction check: recon embedding must match encoder embedding for same input
      const reconEmbMax = maxAbs(reconEmb, emb);
      const reconEmbMean = meanAbs(reconEmb, emb);
      const reconEmbPass = reconEmb.length === emb.length && withinTol(reconEmb, emb);
      // Pixel recon must be finite with expected length (SE channel 64x64 = 4096 when single-channel out)
      let reconFinite = true;
      let reconMaxAbsVal = 0;
      for (let i = 0; i < recon.length; i++) {
        if (!Number.isFinite(recon[i])) reconFinite = false;
        reconMaxAbsVal = Math.max(reconMaxAbsVal, Math.abs(recon[i]));
      }

      return {
        status: "ok",
        cfg_status: cfg.scientific_status,
        execution_provider: "wasm",
        input_shape: [1, channels, patchPx, patchPx],
        embedding_shape: [emb.length],
        recon_shape: [recon.length],
        atol,
        rtol,
        encoder_vs_recorded: {
          max_abs: embMax,
          mean_abs: embMean,
          pass: embPass,
        },
        recon_embedding_vs_encoder: {
          max_abs: reconEmbMax,
          mean_abs: reconEmbMean,
          pass: reconEmbPass,
        },
        reconstruction_pixels: {
          length: recon.length,
          finite: reconFinite,
          max_abs_value: reconMaxAbsVal,
          // Canvas existence is NOT used as numerical proof
          visual_canvas_not_required_for_pass: true,
        },
        pass: embPass && reconEmbPass && reconFinite && recon.length > 0,
      };
    },
    { base: BASE, atol: ATOL, rtol: RTOL },
  );

  // If index page lacks ort, drive Discovery UI path and scrape JSON + run in-page module via Function
  let uiFallback = null;
  if (result.status === "ort_not_in_index") {
    await page.goto(new URL("discovery", BASE).toString(), { waitUntil: "networkidle", timeout: 120000 });
    await page.waitForTimeout(800);
    const buttons = page.getByRole("button");
    const n = await buttons.count();
    for (let i = 0; i < n; i++) {
      const t = (await buttons.nth(i).innerText()).toLowerCase();
      if (t.includes("encode")) {
        await buttons.nth(i).click();
        break;
      }
    }
    await page.waitForTimeout(8000);
    for (let i = 0; i < n; i++) {
      const t = (await buttons.nth(i).innerText()).toLowerCase();
      if (t.includes("reconstruct")) {
        await buttons.nth(i).click();
        break;
      }
    }
    await page.waitForTimeout(12000);
    const pre = page.locator("pre").filter({ hasText: "vs_recorded_embedding_max_abs" });
    const text = (await pre.count()) ? await pre.first().innerText() : "";
    let parsed = null;
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = null;
    }
    const maxAbs = parsed?.vs_recorded_embedding_max_abs;
    const reconLen = parsed?.recon_se_len;
    uiFallback = {
      parsed,
      pass:
        typeof maxAbs === "number" &&
        maxAbs < ATOL &&
        (reconLen == null || reconLen === 4096) &&
        /experimental/i.test(await page.locator("body").innerText()),
      note: "UI scrape fallback — prefer in-page ORT numerical path when available",
    };
    await page.screenshot({
      path: path.join(ROOT, "results", "browser_validation", `${name}_onnx_numerical.png`),
      fullPage: true,
    });
  }

  await browser.close();
  const pass = result.status === "ok" ? Boolean(result.pass) : Boolean(uiFallback?.pass);
  return { browser: name, apiHits: apiHits.length, result, uiFallback, pass };
}

const chromiumResult = await runBrowser(chromium, "chromium");
let firefoxResult = null;
try {
  firefoxResult = await runBrowser(firefox, "firefox");
} catch (e) {
  firefoxResult = { browser: "firefox", pass: false, error: String(e) };
}

const out = {
  atol: ATOL,
  rtol: RTOL,
  chromium: chromiumResult,
  firefox: firefoxResult,
  pass: Boolean(chromiumResult.pass) && Boolean(firefoxResult?.pass),
  note: "Numerical tensor comparison — canvas presence is not accepted as proof of reconstruction accuracy.",
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
if (!out.pass) process.exit(1);
