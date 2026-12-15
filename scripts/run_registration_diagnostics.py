"""Development-only registration and quadrant orientation. Uses brass rows[0,400) and polymer broad."""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from microscientist_core import config
from microscientist_core.coordinates import GridSpec
from microscientist_core.loader import crop_rows, load_channel
from microscientist_core.protocol import load_protocol_freeze, verify_freeze_hash
from microscientist_core.quadrants import quadrant_maps, score_orientations
from microscientist_core.registration import (
    gradient_pair,
    masked_pearson,
    nominal_stage_placement,
    sensitivity_curve,
    translation_search,
)
from microscientist_core.reliability import assess_field

ROOT = config.PROJECT_ROOT
OUT = config.REGISTRATION_DIR
FIG = OUT / "figures"


def save_fig(name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    path = FIG / name
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()
    print("fig", path)


def brass_paths():
    base = config.package_root("brass") / "data" / "Brass" / "SEM_BSD_AFM"
    return {
        "se": base / "sem_secondary_electron.tif",
        "ne": base / "bsd_NE.tif",
        "nw": base / "bsd_NW.tif",
        "se_q": base / "bsd_SE.tif",
        "sw": base / "bsd_SW.tif",
        "afm": base / "afm_height_trace_acquired.tif",
        "sfs": base / "height_shape_from_shading_raw.tif",
    }


def polymer_broad_paths():
    base = config.package_root("polymer") / "data" / "Polymer" / "broad_area" / "SEM_BSD_AFM"
    return {
        "se": base / "sem_se_broad.tif",
        "ne": base / "bsd_ne_broad.tif",
        "nw": base / "bsd_nw_broad.tif",
        "se_q": base / "bsd_se_broad.tif",
        "sw": base / "bsd_sw_broad.tif",
        "afm": base / "afm_topography_trace.tif",
    }


def analyze_brass_dev() -> dict:
    assert verify_freeze_hash()
    p = brass_paths()
    se = crop_rows(load_channel(p["se"], "survey_se"), 0, 400)
    ne = crop_rows(load_channel(p["ne"], "bsd_quadrant"), 0, 400)
    nw = crop_rows(load_channel(p["nw"], "bsd_quadrant"), 0, 400)
    seq = crop_rows(load_channel(p["se_q"], "bsd_quadrant"), 0, 400)
    sw = crop_rows(load_channel(p["sw"], "bsd_quadrant"), 0, 400)
    afm_full = load_channel(p["afm"], "held_out_afm")
    # Place AFM onto SE development crop via nominal stage
    nom = nominal_stage_placement(afm_full.array, afm_full.grid, se.grid)
    afm_on_se = nom["sampled"]
    valid = nom["valid"]
    # AFM overlap with SEM rows[0,400) is a thin strip near the bottom of the
    # development crop. Split valid support by columns so fit/val both see AFM.
    fit_mask = valid.copy()
    fit_mask[:, se.array.shape[1] // 2 :] = False
    val_mask = valid.copy()
    val_mask[:, : se.array.shape[1] // 2] = False

    q = quadrant_maps(ne.array, nw.array, seq.array, sw.array)
    _, _, se_gmag = gradient_pair(se.array)
    afm_gx, afm_gy, afm_gmag = gradient_pair(np.nan_to_num(afm_on_se, nan=np.nanmedian(afm_on_se[np.isfinite(afm_on_se)]) if np.any(np.isfinite(afm_on_se)) else 0))
    # Orientation on fit support
    orient = score_orientations(q["gx"], q["gy"], afm_gx, afm_gy, fit_mask)
    best = orient[0]
    # Nominal correlations on validation support
    nom_corr_mag = masked_pearson(q["gmag"], afm_gmag, val_mask)
    # Independent translation search on fit support using AFM gmag vs q gmag
    search = translation_search(
        afm_full.array,
        afm_full.grid,
        se.array,
        se.grid,
        ref_feature=q["gmag"],
        shift_um=1.5,
        step_um=0.3,
        mask=fit_mask,
    )
    # After search, report validation corr with best translation applied to AFM gmag
    from scipy import ndimage as ndi

    sy = int(round(search["dy_um"] / se.grid.pitch_y_um))
    sx = int(round(search["dx_um"] / se.grid.pitch_x_um))
    shifted = ndi.shift(np.nan_to_num(afm_gmag, nan=0.0), (sy, sx), order=1, cval=0.0)
    search_val = masked_pearson(q["gmag"], shifted, val_mask)

    sens = sensitivity_curve(
        afm_gmag, q["gmag"], val_mask, se.grid.pitch_y_um, se.grid.pitch_x_um
    )

    # Figures
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 3, 1)
    plt.imshow(se.array, cmap="gray")
    plt.title("Brass SE dev rows[0,400)")
    plt.colorbar(fraction=0.046)
    plt.subplot(1, 3, 2)
    plt.imshow(q["qsum"], cmap="gray")
    plt.title("Quadrant sum")
    plt.subplot(1, 3, 3)
    plt.imshow(q["gmag"], cmap="magma")
    plt.title("Quadrant |G| proxy")
    save_fig("brass_dev_survey.png")

    plt.figure(figsize=(8, 4))
    plt.subplot(1, 2, 1)
    plt.imshow(np.where(valid, afm_on_se, np.nan), cmap="viridis")
    plt.title("AFM on SE (nominal stage)")
    plt.subplot(1, 2, 2)
    plt.imshow(valid, cmap="gray")
    plt.title(f"Valid overlap n={int(valid.sum())}")
    save_fig("brass_dev_placement.png")

    plt.figure(figsize=(6, 4))
    xs = [r["name"] for r in orient]
    ys = [r["score"] for r in orient]
    plt.bar(xs, ys)
    plt.xticks(rotation=45, ha="right")
    plt.ylabel("mean signed corr vs AFM gradients")
    plt.title("Detector orientation candidates (fit support)")
    save_fig("brass_dev_orientation.png")

    return {
        "field": "brass_main_dev",
        "n_valid_overlap": int(valid.sum()),
        "overlap_um": nom["overlap_um"],
        "nominal_mag_corr_val": nom_corr_mag,
        "search_best_corr_fit": search.get("corr"),
        "search_dx_um": search.get("dx_um"),
        "search_dy_um": search.get("dy_um"),
        "search_mag_corr_val": search_val,
        "orientation_best": best,
        "orientation_table": orient,
        "sensitivity": sens,
        "reliability": assess_field(
            has_quadrants=True,
            placement_corr=nom_corr_mag,
            overlap_fraction=float(valid.mean()),
            orientation_resolved=bool(
                np.isfinite(best["corr_x"])
                and np.isfinite(best["corr_y"])
                and best["score"] > 0.05
            ),
            notes=(
                "Development only; vendor landmark unused. AFM overlap with "
                f"rows[0,400) is thin (n_valid={int(valid.sum())})."
            ),
        ),
    }


def analyze_polymer_broad() -> dict:
    p = polymer_broad_paths()
    se = load_channel(p["se"], "survey_se")
    ne = load_channel(p["ne"], "bsd_quadrant")
    nw = load_channel(p["nw"], "bsd_quadrant")
    seq = load_channel(p["se_q"], "bsd_quadrant")
    sw = load_channel(p["sw"], "bsd_quadrant")
    afm = load_channel(p["afm"], "held_out_afm")
    nom = nominal_stage_placement(afm.array, afm.grid, se.grid)
    afm_on = nom["sampled"]
    valid = nom["valid"]
    q = quadrant_maps(ne.array, nw.array, seq.array, sw.array)
    afm_gx, afm_gy, afm_gmag = gradient_pair(
        np.nan_to_num(afm_on, nan=np.nanmedian(afm_on[np.isfinite(afm_on)]) if np.any(np.isfinite(afm_on)) else 0)
    )
    # Fit/val by columns to keep disjoint supports
    fit_mask = valid.copy()
    fit_mask[:, se.array.shape[1] // 2 :] = False
    val_mask = valid.copy()
    val_mask[:, : se.array.shape[1] // 2] = False
    orient = score_orientations(q["gx"], q["gy"], afm_gx, afm_gy, fit_mask)
    best = orient[0]
    nom_corr = masked_pearson(q["gmag"], afm_gmag, val_mask)

    plt.figure(figsize=(9, 3))
    plt.subplot(1, 3, 1)
    plt.imshow(se.array, cmap="gray")
    plt.title("Polymer broad SE")
    plt.subplot(1, 3, 2)
    plt.imshow(q["gmag"], cmap="magma")
    plt.title("Quadrant |G|")
    plt.subplot(1, 3, 3)
    plt.imshow(np.where(valid, afm_gmag, np.nan), cmap="magma")
    plt.title("AFM |grad| nominal")
    save_fig("polymer_broad_dev.png")

    return {
        "field": "polymer_broad_dev",
        "n_valid_overlap": int(valid.sum()),
        "overlap_um": nom["overlap_um"],
        "nominal_mag_corr_val": nom_corr,
        "orientation_best": best,
        "orientation_table": orient,
        "reliability": assess_field(
            has_quadrants=True,
            placement_corr=nom_corr,
            overlap_fraction=float(valid.mean()),
            orientation_resolved=bool(best["score"] > 0.05 and np.isfinite(best["score"])),
            notes="regionIsCorrelated false; development-only",
        ),
    }


def wire_status() -> dict:
    return {
        "field": "wire_60um",
        "has_quadrants": False,
        "reliability": assess_field(
            has_quadrants=False,
            placement_corr=0.0,
            overlap_fraction=None,
            orientation_resolved=None,
            notes="No BSD quadrants; SE/AFM/EDS only; 60 µm placement not quantitatively validated in Phase 1",
        ),
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    freeze = load_protocol_freeze()
    assert verify_freeze_hash()
    brass = analyze_brass_dev()
    polymer = analyze_polymer_broad()
    wire = wire_status()

    # pairing.json
    pairing = {
        "freeze_sha256": freeze["freeze_sha256"],
        "formulas": {
            "qsum": "NE+NW+SE+SW",
            "gx": "((NE+SE)-(NW+SW))/Qsum",
            "gy": "((NE+NW)-(SE+SW))/Qsum",
            "note": "provisional detector proxies, not calibrated slopes",
        },
        "brass_development": {
            "best_orientation": brass["orientation_best"],
            "resolved": brass["reliability"]["geometry"] != "AMBIGUOUS",
            "selection_rule": "max mean signed correlation of (Gx,Gy) vs AFM gradients on fit support rows[0,200)",
        },
        "polymer_broad_development": {
            "best_orientation": polymer["orientation_best"],
            "resolved": polymer["reliability"]["geometry"] != "AMBIGUOUS",
        },
        "wire": {"quadrants": "unavailable"},
    }
    (ROOT / "splits" / "pairing.json").write_text(json.dumps(pairing, indent=2) + "\n")

    # CSV outputs
    with (OUT / "quadrant_orientation.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=["field", "name", "corr_x", "corr_y", "score"]
        )
        w.writeheader()
        for field, table in (
            ("brass_dev", brass["orientation_table"]),
            ("polymer_broad", polymer["orientation_table"]),
        ):
            for row in table:
                w.writerow({"field": field, **row})

    with (OUT / "development_registration.csv").open("w", newline="") as f:
        w = csv.DictWriter(
            f,
            fieldnames=[
                "field",
                "method",
                "metric",
                "value",
                "dx_um",
                "dy_um",
                "n_valid",
            ],
        )
        w.writeheader()
        w.writerow(
            {
                "field": "brass_dev",
                "method": "nominal_stage",
                "metric": "mag_corr_val",
                "value": brass["nominal_mag_corr_val"],
                "dx_um": 0,
                "dy_um": 0,
                "n_valid": brass["n_valid_overlap"],
            }
        )
        w.writerow(
            {
                "field": "brass_dev",
                "method": "translation_search_fit",
                "metric": "best_corr_fit",
                "value": brass["search_best_corr_fit"],
                "dx_um": brass["search_dx_um"],
                "dy_um": brass["search_dy_um"],
                "n_valid": brass["n_valid_overlap"],
            }
        )
        w.writerow(
            {
                "field": "brass_dev",
                "method": "translation_search_applied",
                "metric": "mag_corr_val",
                "value": brass["search_mag_corr_val"],
                "dx_um": brass["search_dx_um"],
                "dy_um": brass["search_dy_um"],
                "n_valid": brass["n_valid_overlap"],
            }
        )
        w.writerow(
            {
                "field": "polymer_broad",
                "method": "nominal_stage",
                "metric": "mag_corr_val",
                "value": polymer["nominal_mag_corr_val"],
                "dx_um": 0,
                "dy_um": 0,
                "n_valid": polymer["n_valid_overlap"],
            }
        )

    summary = {"brass": brass, "polymer_broad": polymer, "wire": wire}
    # Remove large nested tables for JSON sanity - orientation already in csv
    for block in (summary["brass"], summary["polymer_broad"]):
        block.pop("orientation_table", None)
        block.pop("sensitivity", None)
    (OUT / "dev_analysis_summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n")
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    main()
