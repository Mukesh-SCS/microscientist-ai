#!/usr/bin/env python3
"""Independent AFM scoring after prospective hash verification.

Default refuses to overwrite locked evaluation directories. Pass --out-dir
or --run-id for a new output path; --force only with explicit authorization.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
from pathlib import Path

from microscientist_core.config import PROJECT_ROOT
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
from microscientist_core.protocol import sha256_file, verify_freeze_hash


def main() -> None:
    ap = argparse.ArgumentParser(description="Run evaluation into a new or authorized directory")
    ap.add_argument(
        "--prospective-dir",
        type=Path,
        default=PROJECT_ROOT / "experiments" / "measurement_planning" / "prospective",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Evaluation output directory (required unless --run-id given)",
    )
    ap.add_argument(
        "--run-id",
        type=str,
        default=None,
        help="Writes to experiments/evaluation_runs/<run-id>",
    )
    ap.add_argument(
        "--force",
        action="store_true",
        help="Allow overwrite of an existing locked evaluation_manifest.json",
    )
    ap.add_argument("--n-random", type=int, default=1000)
    args = ap.parse_args()

    assert verify_freeze_hash()
    prosp = args.prospective_dir
    if not verify_target_hashes(prosp):
        raise SystemExit("Prospective target hash verification FAILED — refusing evaluation")

    if args.out_dir is not None:
        out = args.out_dir
    elif args.run_id:
        out = PROJECT_ROOT / "experiments" / "evaluation_runs" / args.run_id
    else:
        raise SystemExit(
            "Refusing default overwrite of experiments/evaluation. "
            "Pass --out-dir PATH or --run-id NAME (and --force only if authorized)."
        )

    if out.exists():
        refuse_overwrite_locked(out, force=args.force)
    out.mkdir(parents=True, exist_ok=True)

    targets = load_targets_csv(prosp / "targets.csv")
    baseline = run_primary_baselines(targets, out)
    write_window_metrics(targets, baseline, out)
    run_budget_sensitivity(targets, out)
    run_registration_sensitivity(targets, out)
    print(f"Running random sensitivity ({args.n_random} reps × 3 fields)...")
    random_rows = run_random_sensitivity(out, n_reps=args.n_random)
    positions = build_proposed_vs_random(baseline, random_rows)
    with (out / "proposed_vs_random.csv").open("w", newline="") as f:
        if positions:
            w = csv.DictWriter(f, fieldnames=list(positions[0].keys()))
            w.writeheader()
            w.writerows(positions)
    run_geometry_comparison(out)
    run_ablation(baseline, out)
    run_failure_cases(baseline, out)

    abl = PROJECT_ROOT / "experiments" / "ablation"
    rob = PROJECT_ROOT / "experiments" / "robustness"
    tables = PROJECT_ROOT / "results" / "tables"
    for d in (abl, rob, tables):
        d.mkdir(parents=True, exist_ok=True)
    for name in ("ablation_results.csv",):
        if (out / name).exists():
            shutil.copy2(out / name, abl / name)
            shutil.copy2(out / name, tables / name)
    for name in (
        "random_policy_results.csv",
        "registration_sensitivity.csv",
        "budget_sensitivity.csv",
        "proposed_vs_random.csv",
    ):
        if (out / name).exists():
            shutil.copy2(out / name, rob / name)
            shutil.copy2(out / name, tables / name)
    for name in ("baseline_comparison.csv", "window_metrics.csv", "geometry_comparison.csv", "failure_cases.csv"):
        if (out / name).exists():
            shutil.copy2(out / name, tables / name)
    for npy in out.glob("random_coverages_*.npy"):
        shutil.copy2(npy, rob / npy.name)

    manifest = {
        "prospective_hashes_verified": True,
        "prospective_dir": str(prosp),
        "parameter_freeze_sha256": json.loads(
            (PROJECT_ROOT / "splits" / "parameter_freeze_v1.json").read_text()
        ).get("parameter_freeze_sha256"),
        "artifacts": {p.name: sha256_file(p) for p in sorted(out.glob("*.csv"))},
        "placement": "LIMITED_conditional_nominal_stage_replay",
        "validated_primary_metric": "NA_LIMITED_PLACEMENT",
        "eds_proxy": "NA",
    }
    (out / "evaluation_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"evaluation_dir": str(out), "n_baseline_rows": len(baseline)}, indent=2))


if __name__ == "__main__":
    main()
