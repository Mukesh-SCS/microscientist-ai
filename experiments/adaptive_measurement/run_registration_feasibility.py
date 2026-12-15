#!/usr/bin/env python3
"""Prespecified registration / BSD–AFM feasibility on synthetic + optional development.

Does NOT optimize evaluation alignment. Exploratory / LIMITED conclusions only.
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

from microscientist_core.adaptive.synthetic_benchmark import SyntheticWorld
from microscientist_core.scoring import afm_gradient_mag


OUT = ROOT / "experiments" / "adaptive_measurement" / "registration_feasibility"


def corr(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 64:
        return float("nan")
    aa, bb = a[m], b[m]
    if np.std(aa) < 1e-12 or np.std(bb) < 1e-12:
        return float("nan")
    return float(np.corrcoef(aa, bb)[0, 1])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    # Development seed (not test seeds used in benchmark)
    dev = SyntheticWorld(seed=7, afm_shift_px=(0, 0)).generate()
    afm_g = afm_gradient_mag(dev["afm"], 0.05, 0.05)
    rows.append({"setting": "synthetic_identity", "pair": "gmag_vs_afm_grad", "corr": corr(dev["gmag"], afm_g), "status": "SYNTHETIC_KNOWN"})
    rows.append({"setting": "synthetic_identity", "pair": "se_vs_afm_grad", "corr": corr(dev["se"], afm_g), "status": "SYNTHETIC_KNOWN"})

    # Prespecified shifts (µm via pixels): not optimized for max corr
    for dy, dx in ((0, 0), (1, 0), (0, 1), (2, 1), (-2, -1)):
        w = SyntheticWorld(seed=7, afm_shift_px=(dy, dx)).generate()
        g = afm_gradient_mag(w["afm"], 0.05, 0.05)
        rows.append(
            {
                "setting": f"prespecified_shift_dy{dy}_dx{dx}",
                "pair": "gmag_vs_afm_grad",
                "corr": corr(w["gmag"], g),
                "status": "SYNTHETIC_PRESPECIFIED",
            }
        )

    # Invalid support: NaN AFM holes
    w_miss = SyntheticWorld(seed=7, missing_afm_holes=3).generate()
    g_miss = afm_gradient_mag(np.nan_to_num(w_miss["afm"], nan=np.nanmedian(w_miss["afm"][np.isfinite(w_miss["afm"])])), 0.05, 0.05)
    rows.append({"setting": "missing_afm_support", "pair": "gmag_vs_afm_grad", "corr": corr(w_miss["gmag"], g_miss), "status": "SYNTHETIC_MISSING_SUPPORT"})

    # Resolution mismatch: downsample AFM gradient then upsample
    g_lo = ndi.zoom(afm_g, 0.25, order=1)
    g_up = ndi.zoom(g_lo, 4.0, order=1)[: afm_g.shape[0], : afm_g.shape[1]]
    rows.append({"setting": "resolution_mismatch", "pair": "gmag_vs_afm_grad_upsampled", "corr": corr(dev["gmag"], g_up), "status": "SYNTHETIC_RESOLUTION"})

    # Optional real development brass if mounted — exploratory only
    real_status = "SKIPPED_UNAVAILABLE"
    try:
        from microscientist_core.fields import brass_survey
        from microscientist_core.loader import load_channel
        from microscientist_core.fields import afm_path
        from microscientist_core.quadrants import quadrant_maps

        sf = brass_survey("development")
        afm = load_channel(afm_path("brass_eval"), "held_out_afm")
        # Use overlapping crop only — no eval-time warp optimization
        gmag = None
        if sf.quadrants is not None:
            q = quadrant_maps(sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"])
            gmag = q["gmag"]
        afm_g_r = afm_gradient_mag(afm.array, afm.grid.pitch_y_um, afm.grid.pitch_x_um)
        # Correlate on a shared min shape via center crop (prespecified, not optimized)
        if gmag is not None:
            h = min(gmag.shape[0], afm_g_r.shape[0], 400)
            w = min(gmag.shape[1], afm_g_r.shape[1], 400)
            gy0 = (gmag.shape[0] - h) // 2
            gx0 = (gmag.shape[1] - w) // 2
            ay0 = (afm_g_r.shape[0] - h) // 2
            ax0 = (afm_g_r.shape[1] - w) // 2
            c = corr(gmag[gy0 : gy0 + h, gx0 : gx0 + w], afm_g_r[ay0 : ay0 + h, ax0 : ax0 + w])
            rows.append({"setting": "brass_development_center_crop", "pair": "gmag_vs_afm_grad", "corr": c, "status": "EXPLORATORY_LIMITED"})
            real_status = "EXPLORATORY_LIMITED"
    except Exception as exc:  # noqa: BLE001
        rows.append({"setting": "brass_development", "pair": "gmag_vs_afm_grad", "corr": float("nan"), "status": f"SKIPPED:{type(exc).__name__}"})

    path = OUT / "feasibility_rows.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["setting", "pair", "corr", "status"])
        w.writeheader()
        w.writerows(rows)

    # Conclusion
    identity = next(r for r in rows if r["setting"] == "synthetic_identity" and r["pair"] == "gmag_vs_afm_grad")
    conclusion = {
        "registration_status": "LIMITED",
        "validated_primary": "NA",
        "synthetic_identity_corr": identity["corr"],
        "real_data_status": real_status,
        "note": (
            "Prespecified synthetic shifts and center-crop development comparison only. "
            "No evaluation-time alignment optimization. Retain LIMITED registration for real fields."
        ),
        "artifact": str(path.relative_to(ROOT)),
    }
    (OUT / "conclusion.json").write_text(json.dumps(conclusion, indent=2))
    print(json.dumps(conclusion, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
