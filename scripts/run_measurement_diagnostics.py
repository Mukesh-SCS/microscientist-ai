"""Phase 2A diagnostics on development fields only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from microscientist_core import config
from microscientist_core.fields import brass_survey, polymer_broad_survey, afm_path
from microscientist_core.loader import load_channel
from microscientist_core.protocol import verify_freeze_hash
from microscientist_core.quadrants import quadrant_maps
from microscientist_core.registration import gradient_pair, masked_pearson, nominal_stage_placement
from microscientist_core.scoring import afm_gradient_mag

ROOT = config.PROJECT_ROOT
OUT = config.REGISTRATION_DIR / "diagnostics_phase2a"


def inventory_breakdown() -> dict:
    inv = pd.read_csv(config.REGISTRATION_DIR / "dataset_inventory.csv")
    return {
        "n_inventory_records": int(len(inv)),
        "by_suffix": inv["suffix"].value_counts().to_dict(),
        "by_role": inv["role"].value_counts().to_dict(),
        "by_material": inv["material"].value_counts().to_dict(),
        "n_unique_absolute_paths": int(inv["absolute_path"].nunique()),
        "note": (
            "263 counts files/records (tif/npy/json/png/md/ipynb/webp/fsexp), "
            "not independent scientific measurements. JSON sidecars and previews "
            "inflate the count relative to unique image planes."
        ),
    }


def brass_diag() -> dict:
    field = brass_survey("development")
    afm = load_channel(afm_path("brass"), "held_out_afm")
    # also processed AFM if present
    proc = config.package_root("brass") / "data" / "Brass" / "SEM_BSD_AFM" / "afm_height_trace_processed.tif"
    retrace = config.package_root("brass") / "data" / "Brass" / "SEM_BSD_AFM" / "afm_height_retrace_acquired.tif"
    nom = nominal_stage_placement(afm.array, afm.grid, field.se_grid)
    valid = nom["valid"]
    afm_on = nom["sampled"]
    q = quadrant_maps(field.quadrants["ne"], field.quadrants["nw"], field.quadrants["se"], field.quadrants["sw"])
    _, _, qmag = q["gx"], q["gy"], q["gmag"]
    agx, agy, agmag = gradient_pair(np.nan_to_num(afm_on, nan=0.0))
    # Native-resolution comparison: sample SE/BSD features at AFM pixel centers via stage
    from microscientist_core.coordinates import index_to_stage, stage_to_index, sample_bilinear

    yy, xx = np.indices(afm.array.shape)
    xs, ys = index_to_stage(yy.astype(float), xx.astype(float), afm.grid)
    # Only AFM pixels whose stage y falls in SE development crop extent
    sx0, sx1, sy0, sy1 = field.se_grid.stage_extent()
    in_dev = (xs >= sx0) & (xs <= sx1) & (ys >= sy0) & (ys <= sy1) & np.isfinite(afm.array)
    # map AFM stage to SE indices and sample qmag
    rr, cc = stage_to_index(xs, ys, field.se_grid)
    q_at_afm = sample_bilinear(qmag, rr, cc)
    g_afm = afm_gradient_mag(afm.array, afm.grid.pitch_y_um, afm.grid.pitch_x_um)
    corr_native = masked_pearson(q_at_afm, g_afm, in_dev & np.isfinite(q_at_afm))
    corr_interp = masked_pearson(qmag, agmag, valid)

    tr_cons = None
    if retrace.exists():
        rt = load_channel(retrace).array
        if rt.shape == afm.array.shape:
            tr_cons = float(np.nanmedian(np.abs(afm.array - rt)))

    n_fit = int(valid.sum())
    # Why Phase1 NA: validation half of thin strip may have near-zero variance / few samples
    left = valid.copy(); left[:, field.se.shape[1]//2:] = False
    right = valid.copy(); right[:, : field.se.shape[1]//2] = False
    return {
        "se_shape": list(field.se.shape),
        "se_pitch_nm": [field.se_grid.pitch_x_um * 1000, field.se_grid.pitch_y_um * 1000],
        "afm_shape": list(afm.array.shape),
        "afm_pitch_nm": [afm.grid.pitch_x_um * 1000, afm.grid.pitch_y_um * 1000],
        "afm_units": afm.meta.get("units", "unknown"),
        "n_valid_interp_on_se": n_fit,
        "n_valid_native_afm_in_dev_extent": int(in_dev.sum()),
        "corr_qmag_vs_afmgrad_interpolated_on_se": corr_interp,
        "corr_qmag_vs_afmgrad_native_afm_samples": corr_native,
        "n_valid_left_half": int(left.sum()),
        "n_valid_right_half": int(right.sum()),
        "phase1_na_explanation": (
            "Development SEM rows[0,400) only graze the AFM stage overlap "
            "(~1.5 um in y). Column-split validation support is thin; Pearson "
            "on interpolated SE-grid samples was NaN/unstable. Native-AFM "
            "sampling is the preferred diagnostic metric."
        ),
        "orientation_score_meaning": (
            "Mean of signed Pearson correlations of (Gx,Gy) vs AFM (gx,gy) on "
            "fit support after candidate axis flips/swaps. Score≪0.05 ⇒ AMBIGUOUS."
        ),
        "trace_retrace_median_abs_diff_um": tr_cons,
        "processed_afm_exists": proc.exists(),
        "qsum_min_max": [float(np.nanmin(q["qsum"])), float(np.nanmax(q["qsum"]))],
        "fraction_invalid_quadrant_denom": float((~q["valid"]).mean()),
    }


def polymer_diag() -> dict:
    field = polymer_broad_survey()
    afm = load_channel(afm_path("polymer_broad"), "held_out_afm")
    nom = nominal_stage_placement(afm.array, afm.grid, field.se_grid)
    q = quadrant_maps(field.quadrants["ne"], field.quadrants["nw"], field.quadrants["se"], field.quadrants["sw"])
    agx, agy, agmag = gradient_pair(np.nan_to_num(nom["sampled"], nan=0.0))
    corr = masked_pearson(q["gmag"], agmag, nom["valid"])
    return {
        "se_shape": list(field.se.shape),
        "n_valid": int(nom["valid"].sum()),
        "corr_qmag_vs_afmgrad_interp": corr,
        "fraction_invalid_quadrant_denom": float((~q["valid"]).mean()),
        "correlation_flag_note": "All polymer regionIsCorrelated flags false in package metadata",
    }


def main() -> None:
    assert verify_freeze_hash()
    OUT.mkdir(parents=True, exist_ok=True)
    report = {
        "inventory": inventory_breakdown(),
        "brass_development": brass_diag(),
        "polymer_broad_development": polymer_diag(),
        "conclusion": (
            "Weak detector-difference vs AFM-gradient association persists on "
            "development fields. Proceed with LIMITED nominal-placement replay "
            "and orientation-invariant magnitude evidence; directional geometry BLOCKED."
        ),
    }
    (OUT / "diagnostics.json").write_text(json.dumps(report, indent=2, default=str) + "\n")
    (OUT / "diagnostics.md").write_text(
        "# Phase 2A diagnostics\n\n"
        + f"Inventory records: {report['inventory']['n_inventory_records']}\n\n"
        + report["inventory"]["note"]
        + "\n\n"
        + f"Brass native-sample corr: {report['brass_development']['corr_qmag_vs_afmgrad_native_afm_samples']}\n"
        + f"Brass interp corr: {report['brass_development']['corr_qmag_vs_afmgrad_interpolated_on_se']}\n"
        + f"Polymer interp corr: {report['polymer_broad_development']['corr_qmag_vs_afmgrad_interp']}\n"
        + "\n"
        + report["conclusion"]
        + "\n"
    )
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
