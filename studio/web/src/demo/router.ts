/** In-browser demo API — recorded synthetic artifacts + optional ONNX inference. */
import { assetUrl } from "../lib/config";
import {
  DEMO_ENCODER,
  DEMO_EXPERIMENTS,
  DEMO_FACTORIAL_K5,
  DEMO_RESIDUAL_K5,
  DEMO_RESIDUAL_BOOTSTRAP,
  DEMO_KERNEL_DIAGNOSTIC,
  DEMO_FIELDS,
  DEMO_K_CURVES,
  DEMO_LIMITATIONS,
} from "./artifacts";
import {
  getSpecimen,
  listSpecimens,
  loadJsonAsset,
  loadResultsSummary,
  resolveDemoSpecimenId,
  tryResolveDemoSpecimenId,
  specimenPreviewUrl,
} from "./dataProvider";
import { encodePatch, fetchF16Array, fetchF32Array, loadModelConfig, maxAbsDiff, reconstructPatch, getInferenceBackend } from "./onnxInference";

type AdaptiveState = {
  sessionId: string | null;
  started: boolean;
  locked: boolean;
  pending: Record<string, unknown> | null;
  idx: number;
  revealed: Record<string, unknown>[];
  fieldId: string;
  replay: { steps: Record<string, unknown>[] } | null;
};

const adaptive: AdaptiveState = {
  sessionId: null,
  started: false,
  locked: false,
  pending: null,
  idx: 0,
  revealed: [],
  fieldId: "synthetic_demo",
  replay: null,
};

function json(data: unknown, status = 200): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json", "X-MicroScientist-Demo": "1" },
  });
}

function previewPath(channel: string, fieldId?: string): string | null {
  const c = channel === "texture" ? "se" : channel;
  const sid = tryResolveDemoSpecimenId(fieldId || "synthetic_demo");
  if (!sid) return null;
  // Never silently substitute SE for unavailable BSD / AFM channels
  if (c === "gmag" || c === "qsum" || c === "bsd") {
    if (sid === "synth_missing_bsd") return null;
    return specimenPreviewUrl(sid, c === "bsd" ? "gmag" : c === "qsum" ? "qsum" : "gmag");
  }
  if (["se", "afm", "se_grad", "mae_recon_se", "mae_residual_se", "mae_recon", "mae_residual"].includes(c)) {
    const file =
      c === "mae_recon" || c === "mae_recon_se"
        ? "mae_recon_se"
        : c === "mae_residual" || c === "mae_residual_se"
          ? "mae_residual_se"
          : c;
    return specimenPreviewUrl(sid, file);
  }
  return null;
}

/** Recorded locked targets were generated from prior_score (SE±BSD fusion). */
function recordedPolicyForSpecimen(hasBsd: boolean): string {
  return hasBsd ? "M2_reliability_fusion" : "B4_se_contrast";
}

function policyAllowedForRecordedTargets(policy: string, hasBsd: boolean): boolean {
  const recorded = recordedPolicyForSpecimen(hasBsd);
  if (policy === recorded) return true;
  // Explicit aliases only — never reuse BSD picks for unrelated methods
  if (hasBsd && (policy === "M2_reliability_fusion" || policy === "demo_recorded_prior")) return true;
  if (!hasBsd && (policy === "B4_se_contrast" || policy === "B2_se_gradient" || policy === "demo_recorded_prior")) {
    return policy === "B4_se_contrast" || policy === "demo_recorded_prior";
  }
  return false;
}

async function fieldsFromCatalog() {
  try {
    const specimens = await listSpecimens();
    return specimens.map((s) => ({
      id: s.id === "synth_relief" ? "synthetic_demo" : s.id,
      label: s.label,
      specimen_id: s.id,
      has_bsd: s.has_bsd,
      has_afm: s.has_afm,
      registration: s.registration,
      note: s.note,
      window_side_px: 24,
      pitch_nm_approx: Math.round(s.pitch_um * 1000),
      sync_navigation: false,
      synthetic: true,
    }));
  } catch {
    return DEMO_FIELDS;
  }
}

async function loadReplay(fieldId: string) {
  const sid = resolveDemoSpecimenId(fieldId);
  return loadJsonAsset<{ steps: Record<string, unknown>[] }>(sid, "adaptive_replay.json");
}

async function loadLocked(fieldId: string) {
  const sid = resolveDemoSpecimenId(fieldId);
  return loadJsonAsset<Record<string, unknown>[]>(sid, "locked_targets.json");
}

export async function handleDemoRequest(path: string, init?: RequestInit): Promise<Response | null> {
  const url = new URL(path, "https://demo.local");
  const p = url.pathname;
  const method = (init?.method || "GET").toUpperCase();
  const fieldParam = url.searchParams.get("field") || "synthetic_demo";

  if (p === "/api/health") {
    return json({
      status: "ok",
      mode: "public_demo",
      demo: true,
      default_run_id: "synthetic_factorial_n100",
      not_live_microscope: true,
      claude: false,
      onnx: true,
      message: "Standalone GitHub Pages demo — no backend",
    });
  }
  if (p === "/api/fields") return json(await fieldsFromCatalog());
  if (p === "/api/policies") return json([
    { id: "M2_reliability_fusion", label: "Recorded targets (SE + BSD available)", needs_bsd: true },
    { id: "B4_se_contrast", label: "Recorded targets (SE only)", needs_bsd: false },
  ]);
  if (p === "/api/experiments") {
    return json(
      DEMO_EXPERIMENTS.filter((e) => e.default).map((e) => ({
        run_id: e.run_id,
        label: e.label,
        default: e.default,
        display_name: e.label,
      })),
    );
  }
  if (p === "/api/datasets/status") {
    const fields = await fieldsFromCatalog();
    return json({
      public_demo: true,
      packages: fields.map((f) => ({ id: f.id, private: false, available: true, synthetic: true })),
      note: "Sponsor packages excluded from GitHub Pages demo",
    });
  }
  if (p === "/api/agent/status") {
    return json({
      claude_enabled: false,
      claude_configured: false,
      engine: "demo_offline",
      demo: true,
      live_agent: false,
      public_pages_uses_api_key: false,
      message: "Public demo has no Claude credentials. Offline recorded assistant only — not live Claude.",
    });
  }
  if (p === "/api/agent/session" && method === "POST") {
    return json({
      session_id: crypto.randomUUID(),
      server_owned: false,
      demo: true,
      note: "Public demo session is a local UI correlation id — reference hiding is a replay convention, not secure isolation",
    });
  }
  if (p === "/api/auth/unlock-claude" || p === "/api/auth/lock-claude") {
    return json({
      status: "unavailable",
      demo: true,
      unlocked: false,
      message: "GitHub Pages demo never unlocks Claude and never sends Claude API requests.",
    }, 403);
  }
  if (p === "/api/agent/ask" || p === "/api/agent/stream" || p === "/api/agent/cancel") {
    return json({
      status: "unavailable",
      demo: true,
      live_agent: false,
      claude_enabled: false,
      answer:
        "Public demo mode has no Claude API and does not use funded API keys. Scientific findings are shown from recorded synthetic tables. Connected Studio keeps keys server-side only.",
      engine: "demo_offline",
      tools_used: [],
    });
  }
  if (p.startsWith("/api/preview/") && p.endsWith("/meta")) {
    const parts = p.split("/");
    const meta = await getSpecimen(resolveDemoSpecimenId(parts[3]));
    if (!meta.channels.includes(parts[4])) return json({status: "unavailable"}, 404);
    return json({displayed_shape_yx: meta.shape, native_row_offset: 0, native_col_offset: 0, pitch_x_um: meta.pitch_um, pitch_y_um: meta.pitch_um});
  }
  if (p.startsWith("/api/preview/")) {
    const parts = p.split("/");
    const channel = parts[parts.length - 1] || "se";
    // path like /api/preview/{field}/{channel} or /api/preview/{channel}
    const maybeField = parts.length >= 5 ? parts[3] : fieldParam;
    const url = previewPath(channel, maybeField);
    if (!url) {
      return json(
        {
          status: "unavailable",
          channel,
          field: maybeField,
          reason: "Channel preview not available for this specimen (no silent SE substitution)",
          demo: true,
        },
        404,
      );
    }
    return json({ url, demo: true });
  }
  if (p.startsWith("/api/figures/")) {
    return json({status: "unavailable", reason: "No matching figure for this endpoint"}, 404);
  }
  if (p === "/api/results/summary" || p.startsWith("/api/results/summary")) {
    let residual = DEMO_RESIDUAL_K5;
    let factorial = DEMO_FACTORIAL_K5;
    let kernel = DEMO_KERNEL_DIAGNOSTIC;
    try {
      const summary = await loadResultsSummary();
      if (Array.isArray(summary.factorial_n100)) factorial = summary.factorial_n100 as typeof DEMO_FACTORIAL_K5;
      if (summary.residual && typeof summary.residual === "object") {
        const agg = (summary.residual as { aggregate?: { method: string; mean_all: number; n_all: number }[] }).aggregate;
        if (agg) residual = agg.map((a) => ({ method: a.method, mean: a.mean_all, n: a.n_all, label: a.method }));
      }
      if (summary.kernel_diagnostic) kernel = summary.kernel_diagnostic as typeof DEMO_KERNEL_DIAGNOSTIC;
    } catch {
      /* use embedded fallbacks */
    }
    return json({
      demo: true,
      run_id: url.searchParams.get("run_id") || "synthetic_factorial_n100",
      registration: "LIMITED / synthetic",
      geometry: "Synthetic association only",
      eds: "NA",
      headline:
        "Corrected n=100 factorial: BSD leads; learned embeddings underperform. Residual GP beats classical adaptive but not BSD.",
      limitations: DEMO_LIMITATIONS,
      factorial,
      residual,
      residual_bootstrap: DEMO_RESIDUAL_BOOTSTRAP,
      kernel_diagnostic: kernel,
      source: "recorded experimental artifacts",
    });
  }
  if (p.startsWith("/api/results/baseline")) {
    return json([]); // no individual demo-specimen evaluation artifact
  }
  if (p.startsWith("/api/results/budget") || p.startsWith("/api/results/random") || p.startsWith("/api/results/registration-sensitivity")) {
    return json([]); // per-specimen data unavailable; aggregate curves are in scientific/audit
  }
  if (p.startsWith("/api/results/failures")) {
    return json([
      { case: "learned_embeddings", note: "Underperform classical descriptors on synthetic factorial (preserved negative)." },
      { case: "learned_kernel_fix", note: "Development NO-GO for lengthscale correction." },
    ]);
  }
  if (p.startsWith("/api/results/window-metrics")) {
    // Do not leak unrevealed adaptive AFM reliefs; geometry-only placeholder
    return json({
      status: "survey_geometry_only",
      scoring_withheld: true,
      reason: "Demo window metrics withhold AFM scoring until recorded reveal steps; use Adaptive Investigation for sequential reveal",
      rows: [],
      demo: true,
    });
  }
  if (p.startsWith("/api/discovery/maps")) {
    const sid = tryResolveDemoSpecimenId(fieldParam);
    if (!sid) {
      return json({ status: "unavailable", reason: `unknown field ${fieldParam}`, demo: true }, 404);
    }
    let meta;
    try {
      meta = await getSpecimen(sid);
    } catch {
      return json({ status: "unavailable", reason: `specimen ${sid} not found`, demo: true }, 404);
    }
    const chans = (meta.channels || ["se"]).filter((id) => id !== "afm");
    const maps = chans.map((id) => ({
      id,
      label: id === "se" ? "SE" : id === "gmag" ? "BSD magnitude" : id === "se_grad" ? "SE gradient" : id.toUpperCase(),
      available: true,
      scoring_only: false,
    }));
    maps.push({
      id: "afm",
      label: "AFM (scoring-only / held out)",
      available: false,
      scoring_only: true,
    });
    return json({
      channels: chans,
      maps,
      note: "Synthetic survey feature maps — recorded demo (not sponsor data). AFM is scoring-only.",
      preview: {
        se: specimenPreviewUrl(sid, "se"),
        gmag: meta.has_bsd ? specimenPreviewUrl(sid, "gmag") : null,
        se_grad: specimenPreviewUrl(sid, "se_grad"),
        afm: null,
      },
      experimental_encoder: DEMO_ENCODER,
    });
  }

  // ONNX inference endpoints (actual browser compute)
  if (p === "/api/demo/onnx/config") {
    try {
      const cfg = await loadModelConfig();
      return json({ ...cfg, demo: true, backend: getInferenceBackend() });
    } catch (e) {
      return json({ status: "error", message: String(e), demo: true }, 500);
    }
  }
  if (p === "/api/demo/onnx/infer" && method === "POST") {
    try {
      const body = JSON.parse(String(init?.body || "{}")) as { field?: string; mode?: string };
      const sid = resolveDemoSpecimenId(body.field || fieldParam);
      const meta = await getSpecimen(sid);
      const patch = meta.onnx_patch;
      const x = await fetchF16Array(assetUrl(`demo/specimens/${sid}/${patch.x}`), 5 * 64 * 64);
      const avail = await fetchF32Array(assetUrl(`demo/specimens/${sid}/${patch.avail}`), 5);
      const mode = body.mode || "encode";
      if (mode === "reconstruct") {
        const result = await reconstructPatch(x, avail);
        const recorded = patch.recorded_embedding || null;
        const agree = recorded ? maxAbsDiff(result.embedding, recorded) : null;
        let vsRecon: number | null = null;
        let reconTensorPass: boolean | null = null;
        if (patch.recon) {
          const ref = await fetchF16Array(
            assetUrl(`demo/specimens/${sid}/${patch.recon}`),
            5 * 64 * 64,
          );
          vsRecon = maxAbsDiff(result.recon, ref);
          reconTensorPass = vsRecon < 1e-3;
        }
        return json({
          status: "ok",
          mode: "reconstruct",
          backend: result.backend,
          experimental: true,
          recorded: false,
          note: "Browser ONNX reconstruction — experimental research model; not a claim of superiority over classical descriptors",
          embedding: Array.from(result.embedding),
          recon_se: Array.from(result.recon.slice(0, 64 * 64)),
          recon_se_len: Math.min(result.recon.length, 64 * 64),
          recon_tensor_len: result.recon.length,
          recon_se_preview_stats: {
            min: Math.min(...Array.from(result.recon.slice(0, 64 * 64))),
            max: Math.max(...Array.from(result.recon.slice(0, 64 * 64))),
          },
          vs_recorded_embedding_max_abs: agree,
          vs_recorded_recon_max_abs: vsRecon,
          recon_tensor_pass: reconTensorPass,
          scientific_status: "EXPERIMENTAL_RESEARCH_MODEL",
        });
      }
      const result = await encodePatch(x, avail);
      const recorded = patch.recorded_embedding || null;
      const agree = recorded ? maxAbsDiff(result.embedding, recorded) : null;
      return json({
        status: "ok",
        mode: "encode",
        backend: result.backend,
        experimental: true,
        recorded: false,
        note: "Browser ONNX embedding — experimental; classical methods remain defaults",
        embedding: Array.from(result.embedding),
        vs_recorded_embedding_max_abs: agree,
        patch: { cy: patch.cy, cx: patch.cx, r0: patch.r0, c0: patch.c0 },
        scientific_status: "EXPERIMENTAL_RESEARCH_MODEL",
      });
    } catch (e) {
      return json({ status: "error", message: String(e), demo: true }, 500);
    }
  }

  if (p.startsWith("/api/planner/targets") || p.startsWith("/api/planner/recommendations")) {
    const policy = url.searchParams.get("policy") || "M2_reliability_fusion";
    const sid = resolveDemoSpecimenId(fieldParam);
    let meta;
    try {
      meta = await getSpecimen(sid);
    } catch {
      return json({ status: "unavailable", reason: `specimen ${sid} unavailable`, demo: true }, 404);
    }
    if (!policyAllowedForRecordedTargets(policy, meta.has_bsd)) {
      const recorded = recordedPolicyForSpecimen(meta.has_bsd);
      const payload = {
        status: "unavailable",
        reason: `No recorded targets for selection method ${policy} on ${sid}. Interactive demo targets exist only for ${recorded} (recorded prior_score artifacts). Other methods are not remapped from BSD picks.`,
        field: fieldParam,
        policy,
        recorded_policy: recorded,
        targets: [] as unknown[],
        demo: true,
      };
      if (p.startsWith("/api/planner/recommendations")) return json([]);
      return json(payload);
    }
    let locked: Array<Record<string, unknown>>;
    try {
      locked = await loadLocked(fieldParam);
    } catch {
      return json({ status: "unavailable", reason: "locked_targets.json missing", targets: [], demo: true }, 404);
    }
    const recordedPolicy = recordedPolicyForSpecimen(meta.has_bsd);
    const targets = locked.map((t, i) => {
      const side = Number(t.side || 24);
      const half = Math.floor(side / 2);
      const cy = Number(t.cy);
      const cx = Number(t.cx);
      const rank = Number(t.rank || i + 1);
      const feats = Array.isArray(t.features) ? (t.features as number[]) : [];
      const evidence_values: Record<string, number> = {};
      if (feats.length > 0 && Number.isFinite(feats[0])) evidence_values.se_mean = feats[0];
      if (meta.has_bsd && feats.length > 3 && Number.isFinite(feats[3])) evidence_values.gmag_mean = feats[3];
      return {
        rank,
        cand_id: t.cand_id,
        region_id: `${fieldParam}:${recordedPolicy}:r${rank}`,
        policy: recordedPolicy,
        selection_method: "recorded_target_set",
        modality: "AFM",
        recommended_measurement: "AFM",
        score: t.score,
        r0: t.r0 ?? Math.max(0, cy - half),
        r1: t.r1 ?? cy + half,
        c0: t.c0 ?? Math.max(0, cx - half),
        c1: t.c1 ?? cx + half,
        cy,
        cx,
        side,
        window: {
          r0: Number(t.r0 ?? Math.max(0, cy - half)),
          r1: Number(t.r1 ?? cy + half),
          c0: Number(t.c0 ?? Math.max(0, cx - half)),
          c1: Number(t.c1 ?? cx + half),
        },
        stage_coordinates_um: {
          stage_x_um: Number(t.x_um ?? cx * meta.pitch_um),
          stage_y_um: Number(t.y_um ?? cy * meta.pitch_um),
        },
        reliability_state: "LIMITED",
        potential_scientific_explanation: "Recorded synthetic prior_score target — demo hypothesis only",
        reason: "Recorded synthetic demonstration target",
        evidence_values,
        provenance: `demo/specimens/${sid}/locked_targets.json`,
        limitations: "Public synthetic demo only — not remapped across selection methods",
      };
    });
    if (p.startsWith("/api/planner/recommendations")) return json(targets);
    return json({ status: "ok", targets, run_id: url.searchParams.get("run_id") || "synthetic_factorial_n100", demo: true });
  }
  if (p.startsWith("/api/planner/export")) {
    const policy = url.searchParams.get("policy") || "M2_reliability_fusion";
    const meta = await getSpecimen(resolveDemoSpecimenId(fieldParam));
    if (!policyAllowedForRecordedTargets(policy, meta.has_bsd)) return json({status: "unavailable", reason: "No recorded targets for selected method"}, 404);
    const locked = await loadLocked(fieldParam);
    if (url.searchParams.get("fmt") === "csv") {
      const keys = ["rank", "cand_id", "policy", "r0", "c0", "r1", "c1", "x_um", "y_um", "score"];
      const quote = (v: unknown) => `"${String(v ?? "").replace(/"/g, '""')}"`;
      return new Response([keys.join(","), ...locked.map(row => keys.map(k => quote(row[k])).join(","))].join("\n"), {headers: {"Content-Type": "text/csv"}});
    }
    return json({demo: true, field: fieldParam, policy, targets: locked, synthetic: true});
  }
  if (p.startsWith("/api/replay/steps")) {
    const sid = tryResolveDemoSpecimenId(fieldParam);
    if (!sid) {
      return json({ status: "unavailable", reason: `unknown field ${fieldParam}`, demo: true }, 404);
    }
    try {
      const meta = await getSpecimen(sid);
      const policy = url.searchParams.get("policy") || "M2_reliability_fusion";
      if (!policyAllowedForRecordedTargets(policy, meta.has_bsd)) return json({status: "unavailable", reason: "No recorded targets for selected method"}, 404);
      const replay = await loadReplay(fieldParam);
      const locked = await loadLocked(fieldParam);
      return json({
        run_id: "synthetic_factorial_n100",
        field: fieldParam,
        specimen_id: sid,
        steps: [
          {
            id: "survey",
            title: "Survey channels",
            detail: "Synthetic SE / BSD survey only (recorded demo).",
            reveal_reference: false,
          },
          {
            id: "lock",
            title: "Lock recorded targets",
            detail: "Specimen-specific recorded target set; not a newly computed ranking.",
            reveal_reference: false,
            targets: locked,
          },
          {
            id: "reveal",
            title: "Reveal held-out AFM (replay UI convention)",
            detail: "Reference hiding is a demo convention — not secure isolation.",
            reveal_reference: true,
          },
        ],
        adaptive_steps_available: (replay.steps || []).length,
        note: "Per-specimen recorded demo steps — not cross-specimen fallback",
        demo: true,
      });
    } catch (e) {
      return json({ status: "unavailable", reason: String(e), field: fieldParam, demo: true }, 404);
    }
  }
  if (p.startsWith("/api/scientific/audit")) {
    const summary = await loadResultsSummary();
    const residual = summary.residual as {aggregate?: {method: string; mean_all: number; n_all: number}[]; bootstrap?: unknown} | undefined;
    return json({
      demo: true,
      encoder: DEMO_ENCODER,
      limitations: DEMO_LIMITATIONS,
      factorial_n100: summary.factorial_n100,
      residual_independent: residual?.aggregate?.map(x => ({method:x.method,mean:x.mean_all,n:x.n_all})) ?? [],
      residual_bootstrap: residual?.bootstrap ?? {},
      kernel_diagnostic: DEMO_KERNEL_DIAGNOSTIC,
      k_curves: DEMO_K_CURVES,
      onnx_model: assetUrl("models/model_config.json"),
      figures: {
        factorial: assetUrl("demo/factorial_K5.png"),
        coverage: assetUrl("demo/coverage_vs_budget.png"),
        residual: assetUrl("demo/residual_K5.png"),
        residual_budget: assetUrl("demo/residual_coverage_vs_budget.png"),
        kernel_diagnostic: assetUrl("demo/learned_kernel_diagnostic.png"),
        mae_curve: assetUrl("demo/mae_curve.png"),
        mae_recon: previewPath("mae_recon_se", fieldParam),
        mae_residual: previewPath("mae_residual_se", fieldParam),
      },
    });
  }

  // Adaptive recorded replay (per-specimen)
  if (p === "/api/adaptive/start" && method === "POST") {
    let body: { field_id?: string } = {};
    try {
      body = JSON.parse(String(init?.body || "{}"));
    } catch {
      body = {};
    }
    const fieldId = body.field_id || fieldParam;
    adaptive.started = false;
    adaptive.sessionId = null;
    adaptive.replay = null;
    adaptive.locked = false;
    adaptive.pending = null;
    adaptive.idx = 0;
    adaptive.revealed = [];
    adaptive.fieldId = fieldId;
    try {
      adaptive.replay = await loadReplay(fieldId);
    } catch (e) {
      return json({ status: "unavailable", reason: String(e), demo: true }, 404);
    }
    adaptive.started = true;
    adaptive.sessionId = crypto.randomUUID();
    return json({
      session_id: adaptive.sessionId,
      status: "ok",
      field_id: fieldId,
      n_candidates: null,
      budget_k: 5,
      label: "SYNTHETIC_RECORDED_REPLAY",
      mode: "offline_acquisition_replay",
      not_live_microscope: true,
      not_newly_computed: true,
      demo: true,
      note: "Recorded replay of a prior synthetic investigation — not live GP updates. Reference hiding is a UI convention, not secure isolation.",
    });
  }
  if (p === "/api/adaptive/tool" && method === "POST") {
    let body: { tool?: string; session_id?: string } = {};
    try {
      body = JSON.parse(String(init?.body || "{}"));
    } catch {
      body = {};
    }
    const tool = body.tool || "";
    if (!adaptive.sessionId || body.session_id !== adaptive.sessionId) return json({status: "error", reason: "Replay session expired or replaced"}, 409);
    const steps = adaptive.replay?.steps || [];
    if (!adaptive.started && tool !== "start_investigation") {
      return json({ status: "error", reason: "start investigation first", demo: true });
    }
    if (!steps.length && tool !== "start_investigation") {
      return json({ status: "unavailable", reason: "no recorded adaptive steps for this specimen", demo: true });
    }
    if (tool === "inspect_available_evidence") {
      return json({
        status: "ok",
        n_candidates: null,
        n_observed: adaptive.revealed.length,
        budget_remaining: 5 - adaptive.revealed.length,
        channels: "synthetic survey SE/BSD (recorded)",
        demo: true,
        recorded: true,
      });
    }
    if (tool === "propose_next_measurement") {
      if (adaptive.locked) return json({status:"error", reason:"Reveal the locked measurement first"});
      if (adaptive.idx >= steps.length) return json({ status: "budget_exhausted", demo: true });
      adaptive.pending = steps[adaptive.idx];
      adaptive.locked = false;
      const step = adaptive.pending;
      return json({
        status: "ok",
        step: adaptive.idx + 1,
        proposal: {
          cand_id: step.cand_id,
          mean: step.mean,
          std: step.std,
          ucb: null, // not recorded in this replay artifact
          cy: step.cy,
          cx: step.cx,
        },
        demo: true,
        recorded: true,
        note: "Recorded proposal — not a newly computed scientific prediction",
      });
    }
    if (tool === "inspect_prediction") {
      const hist = (adaptive.replay as { prediction_history?: { samples: unknown[] }[] } | null)?.prediction_history;
      const sample = hist?.[adaptive.revealed.length]?.samples;
      if (!sample) {
        return json({
          status: "unavailable",
          reason: "No recorded prediction snapshot at this replay step",
          demo: true,
          recorded: true,
        });
      }
      return json({ status: "ok", sample, demo: true, recorded: true, note: "Recorded GP snapshot" });
    }
    if (tool === "inspect_uncertainty") {
      const hist = (adaptive.replay as { prediction_history?: { samples: { std: number }[] }[] } | null)?.prediction_history;
      const sample = hist?.[adaptive.revealed.length]?.samples;
      if (!sample || !sample.length) {
        return json({
          status: "unavailable",
          reason: "No recorded uncertainty snapshot at this replay step (will not invent values)",
          demo: true,
          recorded: true,
        });
      }
      return json({
        status: "ok",
        mean_std: sample.reduce((a, b) => a + b.std, 0) / sample.length,
        max_std: Math.max(...sample.map((s) => s.std)),
        sample: [...sample].sort((a, b) => b.std - a.std).slice(0, 20),
        note: "Recorded GP snapshot — not calibrated physical uncertainty; not newly computed",
        demo: true,
        recorded: true,
      });
    }
    if (tool === "lock_measurement") {
      if (!adaptive.pending) return json({ status: "error", reason: "no pending proposal", demo: true });
      adaptive.locked = true;
      return json({ status: "ok", locked: true, cand_id: adaptive.pending.cand_id, demo: true });
    }
    if (tool === "reveal_recorded_observation") {
      if (!adaptive.locked || !adaptive.pending) return json({ status: "WITHHELD", reason: "lock required", demo: true });
      const step = adaptive.pending;
      adaptive.revealed.push(step);
      adaptive.idx += 1;
      adaptive.pending = null;
      adaptive.locked = false;
      return json({
        status: "ok",
        observable: step.observable,
        relief: step.relief,
        cand_id: step.cand_id,
        budget_used: adaptive.revealed.length,
        budget_k: 5,
        image_bytes_returned: false,
        demo: true,
        recorded: true,
      });
    }
    if (tool === "update_scientific_model") {
      return json({
        status: "ok",
        n_observations: adaptive.revealed.filter((s) => s.observable).length,
        n_unobservable: adaptive.revealed.filter((s) => !s.observable).length,
        demo: true,
        recorded: true,
        note: "Recorded replay — model state is illustrative, not live GP update",
      });
    }
    if (tool === "summarize_investigation") {
      return json({
        status: "ok",
        label: "SYNTHETIC_RECORDED_REPLAY",
        mode: "offline_acquisition_replay",
        not_live_microscope: true,
        not_newly_computed: true,
        // Only steps already revealed — never future measurements
        steps: adaptive.revealed,
        budget_used: adaptive.revealed.length,
        budget_k: 5,
        demo: true,
        recorded: true,
        note: "Reference hiding in the public demo is a replay UI convention, not secure scientific isolation",
      });
    }
    return json({ status: "unknown_tool", tool, demo: true });
  }

  if (p.startsWith("/api/")) {
    return json(
      {
        status: "demo_unavailable",
        path: p,
        message: "This endpoint requires a connected scientific backend. Public demo serves synthetic recorded artifacts only.",
        demo: true,
      },
      503,
    );
  }
  return null;
}

/** Resolve img/src style API preview paths to static demo assets. */
export function demoAssetForApiPath(path: string): string | null {
  if (path.startsWith("/api/preview/")) {
    const parts = new URL(path, "https://demo.local").pathname.split("/").filter(Boolean);
    // /api/preview/{channel} or /api/preview/{field}/{channel}
    if (parts.length >= 4) {
      return previewPath(parts[parts.length - 1], parts[parts.length - 2]);
    }
    const channel = parts[parts.length - 1] || "se";
    return previewPath(channel);
  }
  if (path.startsWith("/api/figures/")) {
    const name = new URL(path, "https://demo.local").pathname.split("/").pop();
    if (name === "factorial_K5") return assetUrl("demo/factorial_K5.png");
    if (name === "residual_K5") return assetUrl("demo/residual_K5.png");
    return null;
  }
  return null;
}
