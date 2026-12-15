#!/usr/bin/env python3
"""Exploratory real replay with physically matched window budgets.

Stage-coordinate mapping onto the **native AFM grid**. Does not resize AFM onto
the survey, does not normalize image indices, and does not clamp out-of-support
requests into valid observations.

EXPLORATORY / LIMITED — not independent validation. Prior index-mapped results
are preserved under exploratory_real_physical_index_mapped/.
"""
from __future__ import annotations

import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig
from microscientist_core.adaptive.replay import AdaptiveInvestigation
from microscientist_core.adaptive.synthetic_benchmark import select_by_score, select_random
from microscientist_core.coordinates import GridSpec, map_survey_pick_to_native_afm
from microscientist_core.quadrants import quadrant_maps
from microscientist_core.scoring import coverage_on_native_afm

OUT = ROOT / "experiments" / "adaptive_measurement" / "exploratory_real_physical"
LEGACY = ROOT / "experiments" / "adaptive_measurement" / "exploratory_real_physical_index_mapped"


def _preserve_legacy() -> None:
    """Keep previously published index-mapped artifacts for provenance."""
    if not OUT.exists() or LEGACY.exists():
        return
    marker = OUT / "physical_budget_comparison.csv"
    if marker.is_file():
        shutil.copytree(OUT, LEGACY)
        (LEGACY / "DEPRECATED.txt").write_text(
            "Index-normalized SEM→AFM mapping + AFM zoom. Superseded by stage-coordinate "
            "native mapping in exploratory_real_physical/. Do not use for headline claims.\n"
        )


def _load(name: str):
    from microscientist_core.fields import afm_path, brass_survey, polymer_fine_survey, wire_60_survey
    from microscientist_core.loader import load_channel

    if name == "brass_eval":
        sf, side = brass_survey("evaluation"), 50
    elif name == "polymer_fine":
        sf, side = polymer_fine_survey(), 50
    elif name == "wire_60um":
        sf, side = wire_60_survey(), 200
    else:
        raise KeyError(name)
    afm = load_channel(afm_path(name), "held_out_afm")
    gmag = qsum = None
    if sf.quadrants is not None:
        q = quadrant_maps(sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"])
        gmag, qsum = q["gmag"], q["qsum"].astype(float)
    return sf, afm, gmag, qsum, side


def _down_grid(full: GridSpec, step: int, shape_yx: tuple[int, int]) -> GridSpec:
    return GridSpec(
        shape_yx=shape_yx,
        origin_x_um=full.origin_x_um,
        origin_y_um=full.origin_y_um,
        width_um=full.width_um,
        height_um=full.height_um,
        x_increasing_with_col=full.x_increasing_with_col,
        y_increasing_with_row=full.y_increasing_with_row,
    )


def main() -> int:
    _preserve_legacy()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    meta_fields = []
    for name in ("brass_eval", "polymer_fine", "wire_60um"):
        try:
            sf, afm, gmag, qsum, side_native = _load(name)
        except Exception as exc:  # noqa: BLE001
            (OUT / f"skip_{name}.txt").write_text(f"{type(exc).__name__}: {exc}")
            continue
        se = sf.se.astype(float)
        pitch_survey = float(sf.se_grid.pitch_x_um)
        physical_um = side_native * pitch_survey
        step = max(1, se.shape[0] // 256)
        se_s = se[::step, ::step]
        gmag_s = None if gmag is None else gmag[::step, ::step]
        qsum_s = None if qsum is None else qsum[::step, ::step]
        pitch_s = pitch_survey * step
        side_s = max(8, int(round(physical_um / pitch_s)))
        side_s = min(side_s, min(se_s.shape) // 2 * 2)
        physical_actual = side_s * pitch_s
        fair = abs(physical_actual - physical_um) <= 0.05 * physical_um
        survey_grid = _down_grid(sf.se_grid, step, se_s.shape)

        cands = generate_candidates(
            se=se_s,
            gmag=gmag_s,
            qsum=qsum_s,
            side=side_s,
            pitch_y_um=pitch_s,
            pitch_x_um=pitch_s,
            stride=max(4, side_s // 2),
            origin_y_um=survey_grid.origin_y_um,
            origin_x_um=survey_grid.origin_x_um,
            field_id=name,
        )
        budget = 5
        red = pitch_s * side_s * 0.8
        methods = {
            "random": select_random(cands, budget, seed=11, redundancy_um=red),
            "se_intensity": select_by_score(cands, budget, red, lambda c: c.features[0]),
        }
        if gmag_s is not None:
            methods["bsd_magnitude"] = select_by_score(cands, budget, red, lambda c: c.features[3])
            methods["equal_weight_fusion"] = select_by_score(
                cands, budget, red, lambda c: 0.5 * c.features[0] + 0.5 * c.features[3]
            )

        # Adaptive GP: survey planning only; observations via native AFM stage map
        inv = AdaptiveInvestigation(
            field_id=name,
            se=se_s,
            afm=np.full(se_s.shape, np.nan),  # never use resized AFM
            gmag=gmag_s,
            qsum=qsum_s,
            pitch_y_um=pitch_s,
            pitch_x_um=pitch_s,
            side=side_s,
            budget_k=budget,
            stride=max(4, side_s // 2),
            origin_y_um=survey_grid.origin_y_um,
            origin_x_um=survey_grid.origin_x_um,
            config=AdaptiveGPConfig(seed=11, lengthscale_um=pitch_s * side_s, redundancy_um=red),
            label="EXPLORATORY_PHYSICAL_BUDGET_STAGE",
            survey_grid=survey_grid,
            afm_native=afm.array,
            afm_grid=afm.grid,
            physical_window_um=physical_um,
        )
        t0 = time.time()
        summary = inv.run_automatic()
        methods["adaptive_gp"] = [{"cy": s["proposed"]["cy"], "cx": s["proposed"]["cx"]} for s in summary["steps"]]
        rt = time.time() - t0
        inv.save_log(OUT / f"{name}_adaptive_log.json")

        for mname, picks in methods.items():
            survey_wins = []
            n_unobs = 0
            for p in picks:
                mapped = map_survey_pick_to_native_afm(
                    cy=int(p["cy"]),
                    cx=int(p["cx"]),
                    side_px=side_s,
                    survey_grid=survey_grid,
                    afm_grid=afm.grid,
                    physical_side_um=physical_um,
                )
                if not mapped.get("observable"):
                    n_unobs += 1
                # Scoring uses survey windows in stage space via coverage_on_native_afm
                half = side_s // 2
                survey_wins.append(
                    {
                        "r0": int(p["cy"]) - half,
                        "c0": int(p["cx"]) - half,
                        "r1": int(p["cy"]) - half + side_s,
                        "c1": int(p["cx"]) - half + side_s,
                        "cy": int(p["cy"]),
                        "cx": int(p["cx"]),
                    }
                )
            cov = coverage_on_native_afm(survey_wins, survey_grid, afm)
            rows.append(
                {
                    "field": name,
                    "method": mname,
                    "K": budget,
                    "coverage_native": cov.get("coverage"),
                    "n_proxy_native": cov.get("n_proxy"),
                    "n_unobservable_windows": cov.get("n_zero_overlap_windows"),
                    "n_partial_windows": cov.get("n_partial_windows"),
                    "physical_window_um_target": physical_um,
                    "physical_window_um_downsampled": physical_actual,
                    "physical_fair": fair,
                    "side_survey_down_px": side_s,
                    "step": step,
                    "n_candidates": len(cands),
                    "n_unobservable_adaptive": sum(1 for s in summary["steps"] if not s["observable"])
                    if mname == "adaptive_gp"
                    else n_unobs,
                    "runtime_s": rt if mname == "adaptive_gp" else "",
                    "label": "EXPLORATORY_PHYSICAL_BUDGET_STAGE",
                    "registration": "LIMITED",
                    "headline_eligible": False,  # real-data replay remains LIMITED / not headline
                    "mapping": "stage_coordinate_native_afm",
                    "note": "Native-grid stage mapping; EXPLORATORY only; excluded from headline claims",
                }
            )

        meta_fields.append(
            {
                "field": name,
                "physical_fair": fair,
                "physical_um_target": physical_um,
                "physical_um_actual": physical_actual,
                "headline_eligible": False,
                "mapping": "stage_coordinate_native_afm",
            }
        )

    if not rows:
        (OUT / "status.json").write_text(json.dumps({"status": "NO_DATA"}))
        return 0
    with (OUT / "physical_budget_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    report = {
        "label": "EXPLORATORY_PHYSICAL_BUDGET_STAGE",
        "registration": "LIMITED",
        "independent_validation": False,
        "headline_eligible": False,
        "mapping": "stage_coordinate_native_afm",
        "fields": meta_fields,
        "headline_included": [],
        "headline_excluded": [m["field"] for m in meta_fields],
        "exclusion_reason": (
            "Corrected stage-coordinate replay is EXPLORATORY/LIMITED only; "
            "not used for headline scientific claims. Prior index-mapped artifacts "
            "preserved under exploratory_real_physical_index_mapped/."
        ),
        "legacy_index_mapped": str(LEGACY.relative_to(ROOT)) if LEGACY.exists() else None,
        "artifact": "physical_budget_comparison.csv",
    }
    (OUT / "meta.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
