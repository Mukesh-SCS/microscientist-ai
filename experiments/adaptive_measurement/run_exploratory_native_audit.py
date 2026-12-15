#!/usr/bin/env python3
"""Audit exploratory real pipeline vs native-grid retrospective scoring.

Documents that downsampled adaptive coverage must NOT be compared directly
to original native-grid static Challenge studies. EXPLORATORY only.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig
from microscientist_core.adaptive.replay import AdaptiveInvestigation
from microscientist_core.adaptive.synthetic_benchmark import coverage_top_decile, _windows_from_picks
from microscientist_core.quadrants import quadrant_maps
from microscientist_core.scoring import afm_gradient_mag, top_decile_mask

OUT = ROOT / "experiments" / "adaptive_measurement" / "exploratory_real"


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


def map_window_to_native(w: dict, *, step: int, side_s: int, side_native: int, afm_shape, se_shape_s) -> dict:
    """Map downsampled window center to approximate native AFM indices via relative position."""
    cy_s, cx_s = int(w["cy"]), int(w["cx"])
    # Survey downsample was se[::step]; AFM was zoomed to se_s shape
    # Relative coords in [0,1] on downsampled grid → native AFM grid
    fy = cy_s / max(se_shape_s[0] - 1, 1)
    fx = cx_s / max(se_shape_s[1] - 1, 1)
    cy_n = int(round(fy * (afm_shape[0] - 1)))
    cx_n = int(round(fx * (afm_shape[1] - 1)))
    half = side_native // 2
    r0 = max(0, cy_n - half)
    c0 = max(0, cx_n - half)
    r1 = min(afm_shape[0], r0 + side_native)
    c1 = min(afm_shape[1], c0 + side_native)
    return {"r0": r0, "c0": c0, "r1": r1, "c1": c1, "cy": cy_n, "cx": cx_n}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    audit_rows = []
    findings = []
    for name in ("brass_eval", "polymer_fine", "wire_60um"):
        try:
            sf, afm, gmag, qsum, side = _load(name)
        except Exception as exc:  # noqa: BLE001
            findings.append({"field": name, "status": f"SKIP:{type(exc).__name__}"})
            continue
        se = sf.se.astype(float)
        step = max(1, se.shape[0] // 256)
        se_s = se[::step, ::step]
        gmag_s = None if gmag is None else gmag[::step, ::step]
        qsum_s = None if qsum is None else qsum[::step, ::step]
        afm_s = ndi.zoom(afm.array, (se_s.shape[0] / afm.array.shape[0], se_s.shape[1] / afm.array.shape[1]), order=1)
        side_s = max(8, side // step)
        pitch_s = float(sf.se_grid.pitch_x_um) * step
        pitch_n = float(afm.grid.pitch_x_um)

        physical_window_um_down = side_s * pitch_s
        physical_window_um_native_intent = side * float(sf.se_grid.pitch_x_um)

        cands = generate_candidates(
            se=se_s, gmag=gmag_s, qsum=qsum_s, side=side_s,
            pitch_y_um=pitch_s, pitch_x_um=pitch_s, stride=max(4, side_s // 2), field_id=name,
        )
        inv = AdaptiveInvestigation(
            field_id=name, se=se_s, afm=afm_s, gmag=gmag_s, qsum=qsum_s,
            pitch_y_um=pitch_s, pitch_x_um=pitch_s, side=side_s, budget_k=5,
            stride=max(4, side_s // 2),
            config=AdaptiveGPConfig(seed=11, lengthscale_um=pitch_s * side_s, redundancy_um=pitch_s * side_s * 0.8),
            label="EXPLORATORY_REAL_AUDIT",
        )
        summary = inv.run_automatic()
        picks = [{"cy": s["proposed"]["cy"], "cx": s["proposed"]["cx"]} for s in summary["steps"]]
        wins_s = _windows_from_picks(picks, side_s)
        cov_down = coverage_top_decile(wins_s, afm_s, pitch_s)

        # Native retrospective scoring of mapped targets
        wins_n = [map_window_to_native(w, step=step, side_s=side_s, side_native=side, afm_shape=afm.array.shape, se_shape_s=se_s.shape) for w in wins_s]
        cov_native = coverage_top_decile(wins_n, afm.array, pitch_n)

        row = {
            "field": name,
            "step": step,
            "se_native_shape": list(se.shape),
            "se_down_shape": list(se_s.shape),
            "afm_native_shape": list(afm.array.shape),
            "afm_down_shape": list(afm_s.shape),
            "side_native_px": side,
            "side_down_px": side_s,
            "pitch_survey_um": float(sf.se_grid.pitch_x_um),
            "pitch_down_um": pitch_s,
            "pitch_afm_native_um": pitch_n,
            "physical_window_um_downsampled": physical_window_um_down,
            "physical_window_um_policy_intent": physical_window_um_native_intent,
            "physical_match": abs(physical_window_um_down - physical_window_um_native_intent) < 0.05,
            "n_candidates_down": len(cands),
            "coverage_downsampled_grid": cov_down["coverage"],
            "coverage_native_retrospective": cov_native["coverage"],
            "n_proxy_down": cov_down["n_proxy"],
            "n_proxy_native": cov_native["n_proxy"],
            "n_unobservable": sum(1 for s in summary["steps"] if not s["observable"]),
            "label": "EXPLORATORY_AUDIT",
            "registration": "LIMITED",
            "note": "Do not compare downsampled coverage to Challenge native-grid static tables",
        }
        audit_rows.append(row)
        findings.append(
            {
                "field": name,
                "downsampling_changes_resolution": True,
                "afm_zoom_alters_gradient_stats": True,
                "physical_window_preserved": row["physical_match"],
                "coverage_delta_native_minus_down": (
                    None
                    if not (np.isfinite(cov_native["coverage"]) and np.isfinite(cov_down["coverage"]))
                    else float(cov_native["coverage"] - cov_down["coverage"])
                ),
            }
        )

    with (OUT / "native_audit_rows.csv").open("w", newline="") as f:
        if audit_rows:
            w = csv.DictWriter(f, fieldnames=list(audit_rows[0].keys()))
            w.writeheader()
            w.writerows(audit_rows)
    report = {
        "label": "EXPLORATORY_NATIVE_AUDIT",
        "independent_validation": False,
        "registration": "LIMITED",
        "findings": findings,
        "conclusion": (
            "Survey downsampling and AFM zoom change native resolution, gradient statistics, "
            "and proxy denominators. Locked-target native retrospective scores are reported separately "
            "and must not be pooled with Challenge 1.22 native-grid static results."
        ),
    }
    (OUT / "native_audit_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
