#!/usr/bin/env python3
"""Write splits/parameter_freeze_v1.json BEFORE evaluation AFM scoring."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from microscientist_core.config import PROJECT_ROOT
from microscientist_core.protocol import sha256_bytes, sha256_file, verify_freeze_hash, SEED

CORE = PROJECT_ROOT / "microscientist_core"
DOCS = PROJECT_ROOT / "docs"


def main() -> None:
    assert verify_freeze_hash(), "original protocol freeze hash failed"
    protocol_path = PROJECT_ROOT / "splits" / "protocol_freeze.json"
    amendment_path = DOCS / "PHASE2_PROTOCOL_AMENDMENT.md"
    methods_path = DOCS / "PHASE2_METHODS.md"

    source_files = sorted(
        [
            CORE / n
            for n in (
                "policies.py",
                "selection.py",
                "fields.py",
                "scoring.py",
                "prospective.py",
                "evaluate.py",
                "recommendations.py",
                "access_control.py",
                "quadrants.py",
                "protocol.py",
                "coordinates.py",
                "reliability.py",
            )
        ]
    )
    src_hashes = {str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in source_files}

    payload = {
        "name": "parameter_freeze_v1",
        "utc_timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "original_protocol_path": "splits/protocol_freeze.json",
        "original_protocol_sha256": "13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8",
        "protocol_amendment_path": "docs/PHASE2_PROTOCOL_AMENDMENT.md",
        "protocol_amendment_sha256": sha256_file(amendment_path),
        "methods_path": "docs/PHASE2_METHODS.md",
        "methods_sha256": sha256_file(methods_path),
        "seed": SEED,
        "method_definitions": {
            "B0": "seeded_random",
            "B1": "se_contrast_gaussian_sigma2_absdev_median_p1p99",
            "B2": "se_gradient_gaussian_sigma1_hypot_p1p99",
            "B3": "se_texture_uniform7_variance_p1p99",
            "B4": "bsd_qsum_contrast_gaussian_sigma2_p1p99",
            "B5": "bsd_gmag_p1p99",
            "M1": "same_map_as_B5_primary_quadrant_evidence",
            "M2": "equal_weight_mean_nonconstant_available_channels_sem_fallback_on_wire",
        },
        "fitted_parameters": {
            "note": "No fitted weights; development evidence too weak for reliable weighting",
            "m2_weights": "predetermined_equal_or_drop",
        },
        "channel_selections": {
            "brass_eval": ["sem_secondary_electron", "bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW"],
            "polymer_fine": ["sem_se_15kV", "bsd_ne", "bsd_nw", "bsd_se", "bsd_sw"],
            "wire_60um": ["se_60um_4000px"],
        },
        "normalization": "per_survey_robust_percentile_1_99_to_unit_interval",
        "registration_transformations": {
            "placement": "nominal_stage_pixel_center",
            "label": "LIMITED_conditional_nominal_stage_replay",
            "validated_primary_metric": "NA_or_BLOCKED_where_unvalidated",
        },
        "geometry_limitations": {
            "orientation": "AMBIGUOUS",
            "directional_slope_claims": "BLOCKED",
            "allowed_evidence": "Gmag_orientation_invariant_magnitude",
        },
        "afm_reference_selection": {
            "brass": "afm_height_trace_acquired.tif",
            "polymer_fine": "afm_topography_trace.tif",
            "wire_60um": "afm_topography_retrace_60um_500px.tif",
            "gradient": "physical_pitch_um_gaussian_sigma1_top_decile",
        },
        "eds_proxy_definition": "NA",
        "eds_proxy_reason": "insufficient_development_inclusion_support_for_frozen_threshold",
        "sensitivity_analysis_displacements_um": [0.0, 0.5, 1.0, 2.0],
        "budget": {"primary_K": 5, "sensitivity_K": [1, 2, 3, 4, 5]},
        "window_sides_px": {"brass": 50, "polymer_fine": 50, "wire_60um": 200},
        "random_sensitivity_reps": 1000,
        "failure_and_refusal_criteria": [
            "empty_proxy_returns_NA",
            "missing_quadrants_mark_BSD_methods_unavailable",
            "orientation_unresolved_blocks_directional_geometry",
            "unvalidated_placement_blocks_validated_primary_claim",
            "no_eval_based_retuning",
        ],
        "source_code_sha256": src_hashes,
    }

    out = PROJECT_ROOT / "splits" / "parameter_freeze_v1.json"
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    digest = sha256_bytes(text.encode("utf-8"))
    payload["parameter_freeze_sha256"] = digest
    # Store with hash of body without the hash field
    body = {k: v for k, v in payload.items() if k != "parameter_freeze_sha256"}
    canonical = json.dumps(body, indent=2, sort_keys=True) + "\n"
    digest = sha256_bytes(canonical.encode("utf-8"))
    body["parameter_freeze_sha256"] = digest
    out.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"path": str(out), "sha256": digest}, indent=2))


if __name__ == "__main__":
    main()
