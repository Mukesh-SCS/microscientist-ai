/** Browser WASM ONNX: compare encoder + reconstruction tensors vs recorded references (Chromium + Firefox). */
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

  // Discovery page loads the app bundle that includes onnxruntime-web
  await page.goto(new URL("discovery", BASE).toString(), { waitUntil: "networkidle", timeout: 120000 });
  await page.waitForTimeout(1500);

  const result = await page.evaluate(
    async ({ base, atol, rtol }) => {
      const asset = (p) => new URL(p.replace(/^\//, ""), base).toString();

      const decodeF16 = (buf) => {
        const u16 = new Uint16Array(buf);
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
        return x;
      };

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

      // Prefer app module path used by Pages demo
      let encodePatch, reconstructPatch, compareTensors, fetchF16Array, fetchF32Array, loadModelConfig;
      try {
        const mod = await import(asset("assets/onnxInference.js").replace(/assets\/onnxInference\.js$/, "") + "noop");
        void mod;
      } catch {
        /* bundle hashed — use global demo helpers via dynamic evaluation of inlined ORT */
      }

      const cfg = await (await fetch(asset("models/model_config.json"))).json();
      const meta = await (await fetch(asset("demo/specimens/synth_relief/specimen.json"))).json();
      const patch = meta.onnx_patch;
      const patchPx = patch.patch_px || 64;
      const channels = (patch.channel_order || []).length || 5;

      const xBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.x}`))).arrayBuffer();
      const aBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.avail}`))).arrayBuffer();
      const x = decodeF16(xBuf);
      const avail = new Float32Array(aBuf);
      const recordedEmb = Float32Array.from(patch.recorded_embedding || []);

      let recordedRecon = null;
      if (patch.recon) {
        const rBuf = await (await fetch(asset(`demo/specimens/synth_relief/${patch.recon}`))).arrayBuffer();
        recordedRecon = decodeF16(rBuf);
      }

      // Load ORT — try jsDelivr ESM matching declared 1.21.0, with wasm paths from /ort
      let ort = globalThis.ort;
      if (!ort) {
        try {
          ort = await import("https://cdn.jsdelivr.net/npm/onnxruntime-web@1.21.0/dist/esm/ort.min.js");
          ort = ort.default || ort;
        } catch (e) {
          return { status: "ort_load_failed", error: String(e), note: "Could not load onnxruntime-web" };
        }
      }
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.proxy = false;
      // Prefer local wasm when present
      try {
        ort.env.wasm.wasmPaths = asset("ort/");
      } catch {
        /* ignore */
      }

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

      const embPass = emb.length === recordedEmb.length && withinTol(emb, recordedEmb);

      const mask = new Float32Array(patchPx * patchPx).fill(1);
      const mTensor = new ort.Tensor("float32", mask, [1, 1, patchPx, patchPx]);
      const reconOut = await reconSess.run({ x: xTensor, avail: aTensor, mask: mTensor });
      const recon = reconOut.recon.data;
      const reconEmb = reconOut.embedding.data;

      let reconFinite = true;
      for (let i = 0; i < recon.length; i++) if (!Number.isFinite(recon[i])) reconFinite = false;

      let reconVsRef = null;
      let reconPass = false;
      if (recordedRecon && recordedRecon.length === recon.length) {
        reconVsRef = {
          max_abs: maxAbs(recon, recordedRecon),
          mean_abs: meanAbs(recon, recordedRecon),
          length: recon.length,
          pass: withinTol(recon, recordedRecon) && reconFinite,
        };
        reconPass = reconVsRef.pass;
      } else {
        // Fallback: require recon tensor finite + expected length; still fail closed if no reference
        reconVsRef = {
          max_abs: null,
          mean_abs: null,
          length: recon.length,
          pass: false,
          error: "recorded_recon_tensor_missing",
        };
        reconPass = false;
      }

      const reconEmbPass = reconEmb.length === emb.length && withinTol(reconEmb, emb);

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
          max_abs: maxAbs(emb, recordedEmb),
          mean_abs: meanAbs(emb, recordedEmb),
          pass: embPass,
        },
        reconstruction_vs_recorded: reconVsRef,
        recon_embedding_vs_encoder: {
          max_abs: maxAbs(reconEmb, emb),
          mean_abs: meanAbs(reconEmb, emb),
          pass: reconEmbPass,
        },
        // Canvas presence is NOT accepted as numerical proof
        visual_canvas_not_required_for_pass: true,
        pass: embPass && reconPass && reconFinite,
      };
    },
    { base: BASE, atol: ATOL, rtol: RTOL },
  );

  await page.screenshot({
    path: path.join(ROOT, "results", "browser_validation", `${name}_onnx_numerical.png`),
    fullPage: true,
  });
  await browser.close();
  return { browser: name, apiHits: apiHits.length, result, pass: Boolean(result?.pass) };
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
  note: "Numerical tensor comparison of encoder embeddings AND reconstruction volumes against recorded references — canvas presence is not proof.",
};
fs.mkdirSync(path.dirname(OUT), { recursive: true });
fs.writeFileSync(OUT, JSON.stringify(out, null, 2));
console.log(JSON.stringify(out, null, 2));
if (!out.pass) process.exit(1);
