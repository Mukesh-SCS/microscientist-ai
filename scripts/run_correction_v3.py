#!/usr/bin/env python3
"""
Correction v3: complete skipped random sensitivity + real per-window metrics + SfS.

Preserves v1 and v2 artifacts. Reuses locked v2 prospective targets (unchanged).
Does not retune policies on revealed evaluation outcomes.
"""
from __future__ import annotations

import csv
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from microscientist_core.config import PROJECT_ROOT
from microscientist_core.protocol import SEED, sha256_file, verify_freeze_hash
from microscientist_core.evaluate import (
    build_proposed_vs_random,
    load_targets_csv,
    refuse_overwrite_locked,
    run_ablation,
    run_budget_sensitivity,
    run_failure_cases,
    run_geometry_comparison,
    run_primary_baselines,
    run_random_sensitivity,
    run_registration_sensitivity,
    verify_target_hashes,
    write_window_metrics,
)
from microscientist_core.prospective import FIELD_SEED_OFFSET
from microscientist_core.selection import select_topk
from microscientist_core.fields import brass_survey, polymer_fine_survey, wire_60_survey


def _plot_random_dists(out_e: Path, fig_dir: Path) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig_dir.mkdir(parents=True, exist_ok=True)
    for field in FIELD_SEED_OFFSET:
        npy = out_e / f"random_coverages_{field}.npy"
        if not npy.is_file():
            continue
        arr = np.load(npy)
        finite = arr[np.isfinite(arr)]
        fig, ax = plt.subplots(figsize=(5.2, 3.2))
        ax.hist(finite, bins=40, color="#2dd4bf", edgecolor="#0f1720", alpha=0.9)
        ax.axvline(np.median(finite), color="#f0a202", label="median")
        ax.set_title(f"Random coverage · {field} (v3 corrected)")
        ax.set_xlabel("Coverage fraction")
        ax.set_ylabel("Count")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / f"random_dist_{field}.png", dpi=120)
        plt.close(fig)


def _verify_rep0_matches_b0(targets: list[dict], out_e: Path) -> dict:
    """First random repetition must match primary B0 windows (native indices)."""
    report = {}
    loaders = {
        "brass_eval": lambda: brass_survey("evaluation"),
        "polymer_fine": polymer_fine_survey,
        "wire_60um": wire_60_survey,
    }
    for field, offset in FIELD_SEED_OFFSET.items():
        sf = loaders[field]()
        row_off = int(sf.native_row_offset)
        col_off = int(sf.native_col_offset)
        wins_local = select_topk(
            sf.se.astype(float),
            k=5,
            side=sf.side_px,
            allowed_rows=sf.allowed_rows,
            seed=SEED + offset,
            random_policy=True,
        )
        expected = [
            (int(w["r0"] + row_off), int(w["c0"] + col_off), int(w["r1"] + row_off), int(w["c1"] + col_off))
            for w in wins_local
        ]
        b0 = [
            (int(t["r0"]), int(t["c0"]), int(t["r1"]), int(t["c1"]))
            for t in targets
            if t["field"] == field and t["policy"] == "B0_random"
        ]
        b0.sort()
        expected.sort()
        match = expected == b0
        report[field] = {"match": match, "n_expected": len(expected), "n_b0": len(b0)}
        # Also compare coverage of rep0 vs baseline B0 when both exist
        rand_csv = out_e / "random_policy_results.csv"
        base_csv = out_e / "baseline_comparison.csv"
        if rand_csv.is_file() and base_csv.is_file():
            rr = next(r for r in csv.DictReader(rand_csv.open()) if r["field"] == field)
            br = next(
                r
                for r in csv.DictReader(base_csv.open())
                if r["field"] == field and r["policy"] == "B0_random"
            )
            try:
                a = float(rr.get("rep0_coverage", "nan"))
                b = float(br.get("coverage", "nan"))
                report[field]["rep0_coverage"] = a
                report[field]["b0_coverage"] = b
                report[field]["coverage_match"] = abs(a - b) < 1e-12 or (
                    a != a and b != b
                )
            except ValueError:
                report[field]["coverage_match"] = False
    (out_e / "random_rep0_b0_verification.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n"
    )
    return report


def main() -> None:
    assert verify_freeze_hash()
    prosp = PROJECT_ROOT / "experiments" / "measurement_planning_v2_correction" / "prospective"
    out_e = PROJECT_ROOT / "experiments" / "evaluation_v3_completion"
    if out_e.exists() and (out_e / "evaluation_manifest.json").is_file():
        refuse_overwrite_locked(out_e, force=False)
    out_e.mkdir(parents=True, exist_ok=True)

    assert verify_target_hashes(prosp), "v2 prospective hashes failed"

    targets = load_targets_csv(prosp / "targets.csv")
    print("Scoring v3 baselines from locked v2 targets…")
    baseline = run_primary_baselines(targets, out_e)
    print("Writing real per-window metrics…")
    write_window_metrics(targets, baseline, out_e)
    run_budget_sensitivity(targets, out_e)
    run_registration_sensitivity(targets, out_e)
    print("Running corrected random sensitivity (1000 × 3)…")
    random_rows = run_random_sensitivity(out_e, n_reps=1000)
    positions = build_proposed_vs_random(baseline, random_rows)
    with (out_e / "proposed_vs_random.csv").open("w", newline="") as f:
        if positions:
            w = csv.DictWriter(f, fieldnames=list(positions[0].keys()))
            w.writeheader()
            w.writerows(positions)
    run_geometry_comparison(out_e)
    run_ablation(baseline, out_e)
    run_failure_cases(baseline, out_e)

    fig_dir = PROJECT_ROOT / "results" / "figures" / "correction_v3"
    _plot_random_dists(out_e, fig_dir)
    # Also publish under results/figures for Studio /api/figures/{name}
    for png in fig_dir.glob("random_dist_*.png"):
        shutil.copy2(png, PROJECT_ROOT / "results" / "figures" / png.name)

    verify = _verify_rep0_matches_b0(targets, out_e)
    print("rep0 vs B0:", json.dumps(verify))

    tables = PROJECT_ROOT / "results" / "tables" / "correction_v3"
    tables.mkdir(parents=True, exist_ok=True)
    for name in (
        "baseline_comparison.csv",
        "window_metrics.csv",
        "random_policy_results.csv",
        "proposed_vs_random.csv",
        "geometry_comparison.csv",
        "budget_sensitivity.csv",
        "registration_sensitivity.csv",
        "failure_cases.csv",
        "ablation_results.csv",
    ):
        src = out_e / name
        if src.is_file():
            shutil.copy2(src, tables / name)

    core = sorted((PROJECT_ROOT / "microscientist_core").glob("*.py"))
    manifest = {
        "run_id": "correction_v3",
        "prospective_source": str(prosp.relative_to(PROJECT_ROOT)),
        "prospective_hashes_verified": True,
        "v2_targets_preserved": True,
        "placement": "LIMITED_conditional_nominal_stage_replay",
        "validated_primary_metric": "NA_LIMITED_PLACEMENT",
        "eds_proxy": "NA",
        "directional_geometry": "BLOCKED",
        "artifacts": {p.name: sha256_file(p) for p in sorted(out_e.glob("*.csv"))},
        "random_npy": {
            p.name: sha256_file(p) for p in sorted(out_e.glob("random_coverages_*.npy"))
        },
        "rep0_b0_verification": verify,
    }
    (out_e / "evaluation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    record = {
        "name": "correction_v3_completion",
        "utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "original_protocol_sha256": "13e42159236fd9223dc4cea5f895d9645cc5b59e1995a18e75f986c7f136dad8",
        "parameter_freeze_sha256": "9cf90d3db5eff1a88515b6a25eeadf1f7ac6017b0e94d6640a851060726a7ac7",
        "v2_targets_sha256": sha256_file(prosp / "targets.csv"),
        "v3_baseline_sha256": sha256_file(out_e / "baseline_comparison.csv"),
        "v3_random_sha256": sha256_file(out_e / "random_policy_results.csv"),
        "v3_window_metrics_sha256": sha256_file(out_e / "window_metrics.csv"),
        "source_hashes": {str(p.relative_to(PROJECT_ROOT)): sha256_file(p) for p in core},
        "hypothesis_unchanged": True,
        "evaluation_retuning": False,
        "v1_status": "PRESERVED_FLAGGED_LEAKAGE",
        "v2_status": "PRESERVED",
        "corrections": [
            "completed_1000_rep_random_with_crop_local_native_transform",
            "real_per_window_metrics_not_policy_duplicates",
            "vendor_sfs_retrospective_comparison",
            "polymer_se_bsd_offset_marked_limited",
            "refuse_overwrite_locked_evaluation_dirs",
        ],
        "rep0_b0_verification": verify,
    }
    rec_path = PROJECT_ROOT / "splits" / "correction_records" / "correction_v3_complete.json"
    rec_path.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    print(
        json.dumps(
            {"evaluation": str(out_e), "record": str(rec_path), "verify": verify},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
