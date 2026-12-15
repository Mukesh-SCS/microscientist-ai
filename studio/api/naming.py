"""Human-facing scientific display names. Immutable artifact IDs stay unchanged."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

EXPERIMENT_DISPLAY: Dict[str, str] = {
    "v1_historical": "Original Baseline Study",
    "v2_correction": "Spatially Corrected Study",
    "v3_completion": "Comprehensive Measurement Study",
    "v1_legacy_eval_dir": "Archived Baseline Run",
    "synthetic_demo": "Synthetic World Demonstration",
    "synthetic_world_v2": "Synthetic World Demonstration",
    "synthetic_factorial_n100": "Synthetic Factorial Benchmark",
}

EXPERIMENT_HISTORY_IDS = frozenset({"v1_historical", "v2_correction", "v1_legacy_eval_dir"})
CURRENT_EXPERIMENT_ID = "v3_completion"

FIELD_DISPLAY: Dict[str, str] = {
    "brass_eval": "Cu–Zn Brass",
    "polymer_fine": "Polymer Fine Area",
    "wire_60um": "Superconducting Wire (60 µm)",
    "synthetic_demo": "Surface relief (synthetic)",
    "synth_composition": "Composition-dominated (synthetic)",
    "synth_mixed": "Mixed evidence (synthetic)",
    "synth_noise": "High detector noise (synthetic)",
    "synth_missing_bsd": "Missing BSD (synthetic)",
    "synth_partial_afm": "Partial AFM support (synthetic)",
}

POLICY_DISPLAY: Dict[str, str] = {
    "B0_random": "Random Sampling",
    "B1_se_contrast": "SE Intensity Contrast",
    "B2_se_gradient": "SE Gradient Analysis",
    "B3_se_texture": "SE Texture Analysis",
    "B4_bsd_sum": "BSD Summed Intensity",
    "B5_bsd_diffmag": "BSD Detector Magnitude",
    "M1_quadrant_evidence": "BSD Detector Magnitude",
    "M2_reliability_fusion": "Multimodal Evidence Fusion",
    "A_classical_static": "Static Gaussian Process",
    "B_classical_adaptive": "Adaptive Gaussian Process",
    "residual_reliability_gated": "Physics-Informed Residual Gaussian Process",
    "residual_classical_kernel": "Physics-Informed Residual Gaussian Process (classical kernel)",
    "prior_only_static": "Physics-Informed Prior (static)",
    "C_learned_static": "Experimental Learned Representation Planner (static)",
    "D_learned_adaptive": "Experimental Learned Representation Planner",
    "hybrid_classical_learned_adaptive": "Experimental Hybrid Classical–Learned Planner",
}

# Normal UI presents one BSD Detector Magnitude entry; provenance keeps both IDs.
POLICY_UI_PRIMARY = "M1_quadrant_evidence"
POLICY_UI_EQUIVALENT = "B5_bsd_diffmag"

CHANNEL_DISPLAY: Dict[str, str] = {
    "se": "Secondary Electron",
    "gmag": "BSD Detector Magnitude",
    "bsd": "BSD Detector Magnitude",
    "qsum": "BSD Summed Intensity",
    "afm": "AFM Reference (held-out)",
    "eds": "EDS Intensity (uncalibrated)",
}


def experiment_label(run_id: str) -> str:
    return EXPERIMENT_DISPLAY.get(run_id, run_id)


def field_label(field_id: str) -> str:
    return FIELD_DISPLAY.get(field_id, field_id)


def policy_label(policy_id: str) -> str:
    return POLICY_DISPLAY.get(policy_id, policy_id)


def channel_label(channel_id: str) -> str:
    return CHANNEL_DISPLAY.get(channel_id, channel_id)


def is_history_experiment(run_id: str) -> bool:
    return run_id in EXPERIMENT_HISTORY_IDS


def enrich_experiment(d: Dict[str, Any]) -> Dict[str, Any]:
    rid = d.get("run_id", "")
    out = dict(d)
    out["display_name"] = experiment_label(rid)
    out["label"] = experiment_label(rid)
    out["history"] = is_history_experiment(rid)
    out["defect_warning"] = rid in ("v1_historical", "v1_legacy_eval_dir")
    return out


def policy_catalog() -> List[Dict[str, Any]]:
    """UI-facing policies with M1/B5 grouped."""
    rows = [
        {
            "id": "B0_random",
            "label": POLICY_DISPLAY["B0_random"],
            "family": "baseline",
            "needs_bsd": False,
        },
        {
            "id": "B1_se_contrast",
            "label": POLICY_DISPLAY["B1_se_contrast"],
            "family": "baseline",
            "needs_bsd": False,
        },
        {
            "id": "B2_se_gradient",
            "label": POLICY_DISPLAY["B2_se_gradient"],
            "family": "baseline",
            "needs_bsd": False,
        },
        {
            "id": "B3_se_texture",
            "label": POLICY_DISPLAY["B3_se_texture"],
            "family": "baseline",
            "needs_bsd": False,
        },
        {
            "id": "B4_bsd_sum",
            "label": POLICY_DISPLAY["B4_bsd_sum"],
            "family": "baseline",
            "needs_bsd": True,
        },
        {
            "id": POLICY_UI_PRIMARY,
            "label": POLICY_DISPLAY[POLICY_UI_PRIMARY],
            "family": "proposed",
            "needs_bsd": True,
            "equivalent_to": POLICY_UI_EQUIVALENT,
            "equivalent_ids": [POLICY_UI_PRIMARY, POLICY_UI_EQUIVALENT],
            "method_note": "M1 and B5 share the same Gmag map by design — not independent methods",
        },
        {
            "id": "M2_reliability_fusion",
            "label": POLICY_DISPLAY["M2_reliability_fusion"],
            "family": "proposed",
            "needs_bsd": False,
            "method_note": "Equal-weight mean — not calibrated uncertainty / not Bayesian IG",
            "default": True,
        },
        {
            "id": "A_classical_static",
            "label": POLICY_DISPLAY["A_classical_static"],
            "family": "gaussian_process",
            "needs_bsd": False,
            "default": True,
            "method_note": "Classical survey-feature GP prior; no sequential updates",
        },
        {
            "id": "B_classical_adaptive",
            "label": POLICY_DISPLAY["B_classical_adaptive"],
            "family": "gaussian_process",
            "needs_bsd": False,
            "default": True,
            "method_note": "Classical adaptive GP-UCB; default sequential planner",
        },
        {
            "id": "residual_reliability_gated",
            "label": POLICY_DISPLAY["residual_reliability_gated"],
            "family": "gaussian_process",
            "needs_bsd": True,
            "default": True,
            "method_note": "Physics-informed residual GP with reliability gate; classical methods remain defaults",
        },
        {
            "id": "D_learned_adaptive",
            "label": POLICY_DISPLAY["D_learned_adaptive"],
            "family": "experimental_learned",
            "needs_bsd": False,
            "default": False,
            "experimental": True,
            "method_note": "EXPERIMENTAL — MicroEncoder embeddings underperform classical descriptors on factorial benchmark; not a default",
        },
    ]
    return rows


def display_policy_in_text(text: str) -> str:
    """Best-effort substitution of raw IDs in agent-facing text (does not alter artifacts)."""
    out = text
    # Longer IDs first
    for pid, label in sorted(POLICY_DISPLAY.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(pid, label)
    for fid, label in sorted(FIELD_DISPLAY.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(fid, label)
    for rid, label in sorted(EXPERIMENT_DISPLAY.items(), key=lambda kv: -len(kv[0])):
        out = out.replace(rid, label)
    return out


def friendly_tool_name(name: str) -> str:
    mapping = {
        "list_datasets": "List specimens",
        "inspect_channel": "Inspect channel metadata",
        "inspect_roi": "Inspect region",
        "find_candidate_regions": "Find candidate regions",
        "compare_policies": "Compare selection methods",
        "analyze_geometry": "Analyze geometry evidence",
        "analyze_elemental_evidence": "Analyze elemental evidence",
        "check_registration": "Check registration",
        "recommend_measurement": "Recommend measurement",
        "evaluate_budget": "Evaluate measurement budget",
        "get_random_distribution": "Random sampling distribution",
        "get_registration_sensitivity": "Registration sensitivity",
        "get_provenance": "Experiment provenance",
        "reveal_recorded_measurement": "Reveal recorded measurement",
        "generate_scientific_report": "Generate scientific report",
        "ui_workspace_action": "Update workspace",
        "start_investigation": "Start adaptive investigation",
        "inspect_available_evidence": "Inspect available evidence",
        "propose_next_measurement": "Propose next measurement",
        "inspect_prediction": "Inspect prediction map",
        "inspect_uncertainty": "Inspect uncertainty map",
        "lock_measurement": "Lock measurement target",
        "reveal_recorded_observation": "Reveal recorded observation",
        "update_scientific_model": "Update scientific model",
        "summarize_investigation": "Summarize investigation",
    }
    return mapping.get(name, name)
