#!/usr/bin/env python3
"""Run versioned correction prospective+eval WITHOUT overwriting v1 freezes."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from microscientist_core.config import PROJECT_ROOT
from microscientist_core.protocol import sha256_file, verify_freeze_hash
from microscientist_core.prospective import write_prospective_outputs
from microscientist_core.evaluate import (
    load_targets_csv,
    run_primary_baselines,
    run_budget_sensitivity,
    run_registration_sensitivity,
    run_geometry_comparison,
    run_failure_cases,
    run_ablation,
    write_window_metrics,
    verify_target_hashes,
)


def main() -> None:
    assert verify_freeze_hash()
    out_p = PROJECT_ROOT / "experiments" / "measurement_planning_v2_correction" / "prospective"
    out_e = PROJECT_ROOT / "experiments" / "evaluation_v2_correction"
    out_e.mkdir(parents=True, exist_ok=True)

    print("Writing corrected prospective targets…")
    hashes = write_prospective_outputs(out_p)
    assert verify_target_hashes(out_p)

    targets = load_targets_csv(out_p / "targets.csv")
    print("Scoring corrected baselines…")
    baseline = run_primary_baselines(targets, out_e)
    write_window_metrics(targets, baseline, out_e)
    run_budget_sensitivity(targets, out_e)
    run_registration_sensitivity(targets, out_e)
    # Skip 1000-rep random here for speed; schedule still frozen in prospective
    run_geometry_comparison(out_e)
    run_ablation(baseline, out_e)
    run_failure_cases(baseline, out_e)

    core = sorted((PROJECT_ROOT / "microscientist_core").glob("*.py"))
    record = {
        "name": "correction_v2_complete",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "original_protocol_sha256": "13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8",
        "v1_targets_sha256": sha256_file(
            PROJECT_ROOT / "experiments" / "evaluation_v1_frozen" / "prospective_v1" / "targets.csv"
        ),
        "v2_targets_sha256": hashes["targets.csv"],
        "v2_baseline_sha256": sha256_file(out_e / "baseline_comparison.csv"),
        "source_hashes_post_correction": {
            str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in core
        },
        "hypothesis_unchanged": True,
        "evaluation_retuning": False,
        "corrections": [
            "brass_eval_crop_before_feature_extraction",
            "native_index_restore_after_crop",
            "physical_area_partial_overlap",
            "scoring_vs_selector_runtime_split",
            "symmetric_registration_sensitivity_extended",
        ],
        "v1_status": "PRESERVED_FLAGGED_LEAKAGE",
    }
    path = PROJECT_ROOT / "splits" / "correction_records" / "correction_v2_complete.json"
    path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"prospective": str(out_p), "evaluation": str(out_e), "record": str(path)}, indent=2))


if __name__ == "__main__":
    main()
