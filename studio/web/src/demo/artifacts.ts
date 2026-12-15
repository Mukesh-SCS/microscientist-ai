/**
 * Approved public synthetic demonstration artifacts.
 * Recorded offline acquisition replay — not live scientific computation.
 * No sponsor datasets, credentials, or private weights.
 */

export const DEMO_BANNER =
  "Public synthetic demonstration · recorded acquisition replay · not live microscope control or private data";

/** Fallback fields; live catalog from demo/catalog.json is preferred in router. */
export const DEMO_FIELDS = [
  {
    id: "synthetic_demo",
    label: "Surface relief (synthetic)",
    specimen_id: "synth_relief",
    has_bsd: true,
    has_afm: true,
    registration: "SYNTHETIC / recorded demo",
    note: "Demo seed 9001 · synthetic_world_v2 · not sponsor data",
    window_side_px: 24,
    pitch_nm_approx: 50,
    sync_navigation: false,
    synthetic: true,
  },
  {
    id: "synth_composition",
    label: "Composition-dominated (synthetic)",
    specimen_id: "synth_composition",
    has_bsd: true,
    has_afm: true,
    registration: "SYNTHETIC / recorded demo",
    note: "Demo seed 9002",
    window_side_px: 24,
    pitch_nm_approx: 50,
    sync_navigation: false,
    synthetic: true,
  },
  {
    id: "synth_mixed",
    label: "Mixed evidence (synthetic)",
    specimen_id: "synth_mixed",
    has_bsd: true,
    has_afm: true,
    registration: "SYNTHETIC / recorded demo",
    note: "Demo seed 9003",
    window_side_px: 24,
    pitch_nm_approx: 50,
    sync_navigation: false,
    synthetic: true,
  },
  {
    id: "synth_noise",
    label: "High detector noise (synthetic)",
    specimen_id: "synth_noise",
    has_bsd: true,
    has_afm: true,
    registration: "SYNTHETIC / recorded demo",
    note: "Demo seed 9004",
    window_side_px: 24,
    pitch_nm_approx: 50,
    sync_navigation: false,
    synthetic: true,
  },
  {
    id: "synth_missing_bsd",
    label: "Missing BSD (synthetic)",
    specimen_id: "synth_missing_bsd",
    has_bsd: false,
    has_afm: true,
    registration: "SYNTHETIC / recorded demo",
    note: "Demo seed 9005",
    window_side_px: 24,
    pitch_nm_approx: 50,
    sync_navigation: false,
    synthetic: true,
  },
  {
    id: "synth_partial_afm",
    label: "Partial AFM support (synthetic)",
    specimen_id: "synth_partial_afm",
    has_bsd: true,
    has_afm: true,
    registration: "SYNTHETIC / recorded demo",
    note: "Demo seed 9006",
    window_side_px: 24,
    pitch_nm_approx: 50,
    sync_navigation: false,
    synthetic: true,
  },
];

export const DEMO_POLICIES = [
  { id: "B0_random_seed", label: "Random Sampling", needs_bsd: false, default: true },
  { id: "B2_se_gradient", label: "SE Gradient Analysis", needs_bsd: false, default: true },
  { id: "B4_se_contrast", label: "SE Intensity Contrast", needs_bsd: false, default: true },
  { id: "B5_bsd_diffmag", label: "BSD Detector Magnitude", needs_bsd: true, equivalent_to: "M1_quadrant_evidence", default: true },
  { id: "M1_quadrant_evidence", label: "BSD Detector Magnitude", needs_bsd: true, equivalent_to: "B5_bsd_diffmag", method_note: "Declared equivalent to B5", default: true },
  { id: "M2_reliability_fusion", label: "Multimodal Evidence Fusion", needs_bsd: true, default: true },
  { id: "A_classical_static", label: "Static Gaussian Process", needs_bsd: false, default: true, family: "gaussian_process" },
  { id: "B_classical_adaptive", label: "Adaptive Gaussian Process", needs_bsd: false, default: true, family: "gaussian_process" },
  {
    id: "residual_reliability_gated",
    label: "Physics-Informed Residual Gaussian Process",
    needs_bsd: true,
    default: true,
    family: "gaussian_process",
    method_note: "Classical methods remain defaults; residual GP is complementary",
  },
  {
    id: "D_learned_adaptive",
    label: "Experimental Learned Representation Planner",
    needs_bsd: false,
    default: false,
    experimental: true,
    family: "experimental_learned",
    method_note: "EXPERIMENTAL — negative factorial result; not displayed as superior",
  },
];

export const DEMO_EXPERIMENTS = [
  {
    run_id: "synthetic_factorial_n100",
    label: "Synthetic Factorial Benchmark",
    display_name: "Synthetic Factorial Benchmark",
    default: true,
    status: "demo",
    scientific_status: "SYNTHETIC_RECORDED",
    history: false,
    complete: true,
    known_limitations: [
      "Public synthetic demonstration only",
      "Learned embeddings underperform classical descriptors (negative result)",
    ],
    note: "Approved synthetic n=100 results",
  },
  {
    run_id: "v3_completion",
    label: "Comprehensive Measurement Study",
    display_name: "Comprehensive Measurement Study",
    default: false,
    status: "frozen",
    scientific_status: "SUMMARY_ONLY_IN_DEMO",
    history: false,
    complete: true,
    known_limitations: ["Full private-field tables require connected backend"],
    note: "Frozen Challenge track (summary tables only in public demo)",
  },
];

/** Frozen Challenge summary numbers already published in RESULTS.md (public). */
export const DEMO_BASELINE_ROWS = [
  { field: "synthetic_demo", policy: "B0_random_seed", coverage: 0.051, label: "SYNTHETIC" },
  { field: "synthetic_demo", policy: "B4_se_contrast", coverage: 0.291, label: "SYNTHETIC" },
  { field: "synthetic_demo", policy: "B5_bsd_diffmag", coverage: 0.352, label: "SYNTHETIC" },
  { field: "synthetic_demo", policy: "M1_quadrant_evidence", coverage: 0.352, label: "SYNTHETIC" },
  { field: "synthetic_demo", policy: "M2_reliability_fusion", coverage: 0.331, label: "SYNTHETIC" },
];

export const DEMO_FACTORIAL_K5 = [
  { method: "random", mean: 0.0508, std: 0.0413, n: 100, label: "Random Sampling" },
  { method: "spatial_only_adaptive", mean: 0.0539, std: 0.0518, n: 100, label: "Spatial-only Adaptive" },
  { method: "se_intensity", mean: 0.2908, std: 0.1228, n: 100, label: "SE Intensity Contrast" },
  { method: "bsd_magnitude", mean: 0.3519, std: 0.0523, n: 87, label: "BSD Detector Magnitude" },
  { method: "equal_weight_fusion", mean: 0.3309, std: 0.0572, n: 87, label: "Multimodal Evidence Fusion" },
  { method: "A_classical_static", mean: 0.2971, std: 0.0754, n: 100, label: "Static Gaussian Process" },
  { method: "B_classical_adaptive", mean: 0.2992, std: 0.0560, n: 100, label: "Adaptive Gaussian Process" },
  { method: "C_learned_static", mean: 0.0639, std: 0.1027, n: 100, label: "Experimental Learned Representation Planner (static)" },
  { method: "D_learned_adaptive", mean: 0.0695, std: 0.1103, n: 100, label: "Experimental Learned Representation Planner" },
  { method: "hybrid_classical_learned_adaptive", mean: 0.2447, std: 0.0750, n: 100, label: "Experimental Hybrid Classical–Learned Planner" },
];

/** Independent residual-GP validation (seeds 2000–2039); not the factorial n=100. */
export const DEMO_RESIDUAL_K5 = [
  { method: "bsd_magnitude", mean: 0.3602, n: 35, label: "BSD Detector Magnitude" },
  { method: "prior_only_static", mean: 0.3509, n: 40, label: "Physics-Informed Prior (static)" },
  { method: "residual_reliability_gated", mean: 0.3452, n: 40, label: "Physics-Informed Residual Gaussian Process" },
  { method: "residual_classical_kernel", mean: 0.3434, n: 40, label: "Residual GP (classical kernel)" },
  { method: "B_classical_adaptive", mean: 0.2938, n: 40, label: "Adaptive Gaussian Process" },
  { method: "A_classical_static", mean: 0.2833, n: 40, label: "Static Gaussian Process" },
];

export const DEMO_RESIDUAL_BOOTSTRAP = {
  residual_gated_minus_B: { mean: 0.0514, lo: 0.0349, hi: 0.0688 },
  gated_minus_classical_residual: { mean: 0.0018, lo: -0.0006, hi: 0.0051 },
  residual_gated_minus_bsd: { mean: -0.0205, lo: -0.0293, hi: -0.0121 },
  residual_gated_minus_prior_static: { mean: -0.0057, lo: -0.0117, hi: 0.0004 },
  conclusion: {
    learned_features_incremental: "NEGLIGIBLE",
    overall_superiority_vs_bsd: "NO",
    prior_vs_adaptation: "prior_explains_most",
  },
};

export const DEMO_KERNEL_DIAGNOSTIC = {
  decision: "NO-GO",
  ls_original: 1.0,
  ls_development: 11.45,
  holdout_means: {
    classical_adaptive: 0.312,
    learned_ls_orig: 0.065,
    learned_ls_dev: 0.086,
    learned_ls_composite: 0.081,
  },
  note: "Development-derived lengthscale does not clear GO vs collapsed kernel; no independent eval; classical methods retained.",
};

export const DEMO_K_CURVES: Record<string, { K: number; mean: number; n: number }[]> = {
  "A_classical_static": [
    {
      "K": 1,
      "mean": 0.07813573797666536,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.14183897276097643,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.1989197693575041,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.2498277907802988,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.29705382265071373,
      "n": 100
    }
  ],
  "B_classical_adaptive": [
    {
      "K": 1,
      "mean": 0.07813573797666536,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.1406556272481042,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.19765061832559813,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.24995184311222324,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.2992356532008387,
      "n": 100
    }
  ],
  "C_learned_static": [
    {
      "K": 1,
      "mean": 0.01926986212884566,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.03380170396492566,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.04577330368832003,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.05392419900344068,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.06386061952532804,
      "n": 100
    }
  ],
  "D_learned_adaptive": [
    {
      "K": 1,
      "mean": 0.01926986212884566,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.03339869699144626,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.04614565008208069,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.057473098010761954,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.06949527437913434,
      "n": 100
    }
  ],
  "bsd_magnitude": [
    {
      "K": 1,
      "mean": 0.07762513519041475,
      "n": 87
    },
    {
      "K": 2,
      "mean": 0.15244904114426264,
      "n": 87
    },
    {
      "K": 3,
      "mean": 0.2224985348145251,
      "n": 87
    },
    {
      "K": 4,
      "mean": 0.2884557970834928,
      "n": 87
    },
    {
      "K": 5,
      "mean": 0.35194207503275404,
      "n": 87
    }
  ],
  "equal_weight_fusion": [
    {
      "K": 1,
      "mean": 0.0771927693010261,
      "n": 87
    },
    {
      "K": 2,
      "mean": 0.15044967291575143,
      "n": 87
    },
    {
      "K": 3,
      "mean": 0.21632780882040156,
      "n": 87
    },
    {
      "K": 4,
      "mean": 0.27595600730484054,
      "n": 87
    },
    {
      "K": 5,
      "mean": 0.3308722999789695,
      "n": 87
    }
  ],
  "hybrid_classical_learned_adaptive": [
    {
      "K": 1,
      "mean": 0.07813573797666536,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.12884366673930647,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.17201633565365795,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.20858353472869204,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.2446972985689597,
      "n": 100
    }
  ],
  "random": [
    {
      "K": 1,
      "mean": 0.013290932591118378,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.022598696426950934,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.03265753516699546,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.042962677858431914,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.05084426430695987,
      "n": 100
    }
  ],
  "se_intensity": [
    {
      "K": 1,
      "mean": 0.06652256504997041,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.12974790413169826,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.18823488214802736,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.24207601194078127,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.29081557034821776,
      "n": 100
    }
  ],
  "spatial_only_adaptive": [
    {
      "K": 1,
      "mean": 0.002016441260458404,
      "n": 100
    },
    {
      "K": 2,
      "mean": 0.012826513829473885,
      "n": 100
    },
    {
      "K": 3,
      "mean": 0.026731542065271806,
      "n": 100
    },
    {
      "K": 4,
      "mean": 0.03891499864205389,
      "n": 100
    },
    {
      "K": 5,
      "mean": 0.05391150009659355,
      "n": 100
    }
  ]
};

export const DEMO_LIMITATIONS = [
  "Real-data registration remains LIMITED; validated primary NA.",
  "Directional geometry BLOCKED; EDS quantitative proxy NA where unsupported.",
  "Learned MicroEncoder embeddings underperform classical descriptors on the synthetic factorial (negative result retained).",
  "Learned-kernel lengthscale fix: development NO-GO; still far below classical adaptive.",
  "Residual GP beats classical adaptive on independent seeds but does not beat BSD magnitude; learned gate incremental ≈0.",
  "Physics-informed prior (static) explains most residual-GP benefit vs sequential adaptation.",
  "n=40 early factorial used 48 px embeddings; corrected n=100 uses 64 px — not an unchanged continuation.",
  "Exploratory real-specimen replay remains EXPLORATORY / LIMITED.",
  "Classical adaptive vs static GP: non-significant difference at K=5 on n=100.",
  "Synthetic success does not establish real-instrument performance.",
  "This public page is recorded synthetic demo / static tables — not a live GPU or Claude backend.",
];

/** Recorded adaptive investigation steps (synthetic seed 101). */
export const DEMO_ADAPTIVE_LOG = {
  field_id: "synthetic_demo",
  label: "SYNTHETIC_RECORDED_REPLAY",
  mode: "offline_acquisition_replay",
  not_live_microscope: true,
  budget_k: 5,
  steps: [
    { step: 1, cand_id: "synth:c42_66", observable: true, relief: 1.42, mean: 0.91, std: 1.0, notes: "recorded local AFM relief" },
    { step: 2, cand_id: "synth:c90_120", observable: true, relief: 1.18, mean: 1.05, std: 0.72, notes: "recorded local AFM relief" },
    { step: 3, cand_id: "synth:c54_150", observable: true, relief: 0.95, mean: 0.88, std: 0.55, notes: "recorded local AFM relief" },
    { step: 4, cand_id: "synth:c130_48", observable: false, relief: null, mean: 0.7, std: 0.6, notes: "unobservable — budget consumed" },
    { step: 5, cand_id: "synth:c78_96", observable: true, relief: 1.31, mean: 1.12, std: 0.48, notes: "recorded local AFM relief" },
  ],
};

export const DEMO_REPLAY_STEPS = {
  not_live_microscope: true,
  run_id: "synthetic_factorial_n100",
  steps: [
    { id: "survey", title: "Survey channels", detail: "Synthetic SE / BSD survey only (recorded demo).", reveal_reference: false },
    { id: "discover", title: "Feature discovery", detail: "Classical descriptors on synthetic survey patches.", reveal_reference: false },
    {
      id: "lock",
      title: "Lock measurement windows",
      detail: "Five K=5 windows locked before any AFM reveal (recorded).",
      reveal_reference: false,
      targets: [
        { id: "w1", cy: 42, cx: 66, side: 24 },
        { id: "w2", cy: 90, cx: 120, side: 24 },
        { id: "w3", cy: 54, cx: 150, side: 24 },
        { id: "w4", cy: 130, cx: 48, side: 24 },
        { id: "w5", cy: 78, cx: 96, side: 24 },
      ],
    },
    { id: "recommend", title: "Modality hypotheses", detail: "AFM follow-up hypotheses under synthetic association — not certified registration.", reveal_reference: false },
    {
      id: "reveal",
      title: "Reveal recorded observations",
      detail: "Recorded local relief statistics only. Full-field AFM scoring remains retrospective.",
      reveal_reference: true,
      result: { coverage_note: "Scoring-only metric; not used inside adaptive loop." },
    },
  ],
};

export const DEMO_ENCODER = {
  status: "SYNTHETIC_PRETRAIN_RECORDED",
  param_count: 2846597,
  checkpoint_sha256_prefix: "6651796b",
  note: "Weights not shipped in public Pages build. Reconstruction examples are illustrative synthetic panels.",
  probes: {
    classical_spearman: 0.643,
    mae_spearman: 0.524,
    hybrid_spearman: 0.679,
  },
};

/** Lightweight prediction/uncertainty samples for demo maps. */
export function demoPredictionSample(seed = 101) {
  const out = [];
  let s = seed;
  for (let i = 0; i < 40; i++) {
    s = (s * 1103515245 + 12345) & 0x7fffffff;
    const mean = 0.4 + (s % 1000) / 1000;
    const std = 0.2 + (s % 500) / 1000;
    out.push({
      cand_id: `demo:c${20 + (i % 10) * 16}_${20 + Math.floor(i / 10) * 16}`,
      cy: 20 + (i % 10) * 16,
      cx: 20 + Math.floor(i / 10) * 16,
      mean,
      std,
      ucb: mean + 1.5 * std,
    });
  }
  return out;
}
