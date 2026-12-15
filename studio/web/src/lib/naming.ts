/** Display names — keep IDs for provenance / API calls. */

export const EXPERIMENT_DISPLAY: Record<string, string> = {
  synthetic_factorial_n100: "Synthetic Factorial Benchmark",
  synthetic_demo: "Synthetic World Demonstration",
  synthetic_world_v2: "Synthetic World Demonstration",
  v1_historical: "Original Baseline Study",
  v2_correction: "Spatially Corrected Study",
  v3_completion: "Comprehensive Measurement Study",
  v1_legacy_eval_dir: "Archived Baseline Run",
};

export const POLICY_DISPLAY: Record<string, string> = {
  B0_random: "Random Sampling",
  B1_se_contrast: "SE Intensity Contrast",
  B2_se_gradient: "SE Gradient Analysis",
  B3_se_texture: "SE Texture Analysis",
  B4_bsd_sum: "BSD Summed Intensity",
  B5_bsd_diffmag: "BSD Detector Magnitude",
  M1_quadrant_evidence: "BSD Detector Magnitude",
  M2_reliability_fusion: "Multimodal Evidence Fusion (Equal Weight)",
  A_classical_static: "Static Gaussian Process",
  B_classical_adaptive: "Adaptive Gaussian Process",
  residual_reliability_gated: "Physics-Informed Residual Gaussian Process",
  residual_classical_kernel: "Physics-Informed Residual Gaussian Process (classical kernel)",
  prior_only_static: "Physics-Informed Prior (static)",
  C_learned_static: "Experimental Learned Representation Planner (static)",
  D_learned_adaptive: "Experimental Learned Representation Planner",
  hybrid_classical_learned_adaptive: "Experimental Hybrid Classical–Learned Planner",
};

export const FIELD_DISPLAY: Record<string, string> = {
  brass_eval: "Cu–Zn Brass",
  polymer_fine: "Polymer Fine Area",
  wire_60um: "Superconducting Wire (60 µm)",
  synthetic_demo: "Surface relief (synthetic)",
  synth_composition: "Composition-dominated (synthetic)",
  synth_mixed: "Mixed evidence (synthetic)",
  synth_noise: "High detector noise (synthetic)",
  synth_missing_bsd: "Missing BSD (synthetic)",
  synth_partial_afm: "Partial AFM support (synthetic)",
};

export const CHANNEL_DISPLAY: Record<string, string> = {
  se: "Secondary Electron",
  gmag: "BSD Detector Magnitude",
  bsd: "BSD Detector Magnitude",
  qsum: "BSD Summed Intensity",
  afm: "AFM Reference (held-out)",
  eds: "EDS Intensity (uncalibrated)",
};

export function experimentLabel(id: string) {
  return EXPERIMENT_DISPLAY[id] || id;
}

export function policyLabel(id: string) {
  return POLICY_DISPLAY[id] || id;
}

export function fieldLabel(id: string) {
  return FIELD_DISPLAY[id] || id;
}

export function channelLabel(id: string) {
  return CHANNEL_DISPLAY[id] || id;
}

export function friendlyToolName(name: string) {
  const map: Record<string, string> = {
    list_datasets: "List specimens",
    inspect_channel: "Inspect channel metadata",
    inspect_roi: "Inspect region",
    find_candidate_regions: "Find candidate regions",
    compare_policies: "Compare selection methods",
    analyze_geometry: "Analyze geometry evidence",
    analyze_elemental_evidence: "Analyze elemental evidence",
    check_registration: "Check registration",
    recommend_measurement: "Recommend measurement",
    evaluate_budget: "Evaluate measurement budget",
    get_random_distribution: "Random sampling distribution",
    get_registration_sensitivity: "Registration sensitivity",
    get_provenance: "Experiment provenance",
    reveal_recorded_measurement: "Reveal recorded measurement",
    generate_scientific_report: "Generate scientific report",
    ui_workspace_action: "Update workspace",
    start_investigation: "Start adaptive investigation",
    inspect_available_evidence: "Inspect available evidence",
    propose_next_measurement: "Propose next measurement",
    inspect_prediction: "Inspect prediction map",
    inspect_uncertainty: "Inspect uncertainty map",
    lock_measurement: "Lock measurement target",
    reveal_recorded_observation: "Reveal recorded observation",
    update_scientific_model: "Update scientific model",
    summarize_investigation: "Summarize investigation",
  };
  return map[name] || name;
}
