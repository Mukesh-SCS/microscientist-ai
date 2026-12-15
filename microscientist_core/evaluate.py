"""Independent scoring after prospective lock. AFM/EDS enter only here."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import config
from .coordinates import GridSpec, index_to_stage
from .fields import afm_path, brass_survey, polymer_fine_survey, wire_60_survey
from .loader import load_channel
from .protocol import SEED, sha256_file
from .prospective import FIELD_SEED_OFFSET
from .scoring import (
    coverage_on_native_afm,
    eval_row_stage_band,
    afm_gradient_mag,
    prepare_afm_coverage_context,
)
from .selection import prefix_windows, select_topk
from .quadrants import quadrant_maps, score_orientations, signed_correlation
from .registration import gradient_pair


DISPLACEMENTS_UM = [0.0, 0.5, 1.0, 2.0]  # frozen before evaluation


def verify_target_hashes(prospective_dir: Path) -> bool:
    stored = json.loads((prospective_dir / "target_hashes.json").read_text())
    ok = True
    for name in ("targets.csv", "input_manifest.json", "recommendations.json", "random_seed_schedule.json"):
        p = prospective_dir / name
        dig = sha256_file(p)
        if stored.get(name) != dig:
            ok = False
    return ok


def load_targets_csv(path: Path) -> List[dict]:
    with path.open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k in ("rank", "y", "x", "r0", "c0", "r1", "c1", "side_px", "requested_budget", "realized_in_policy"):
            if k in r and r[k] != "":
                r[k] = int(float(r[k]))
        for k in ("score", "selector_runtime_s"):
            if k not in r:
                continue
            if r[k] not in ("", "nan", "NaN"):
                try:
                    r[k] = float(r[k])
                except (TypeError, ValueError):
                    r[k] = float("nan")
            else:
                r[k] = float("nan")
        if "score" not in r:
            r["score"] = float("nan")
    return rows


def group_windows(rows: List[dict], field: str, policy: str) -> List[dict]:
    wins = [r for r in rows if r["field"] == field and r["policy"] == policy]
    wins.sort(key=lambda w: w["rank"])
    return [
        {
            "rank": w["rank"],
            "y": w["y"],
            "x": w["x"],
            "r0": w["r0"],
            "c0": w["c0"],
            "r1": w["r1"],
            "c1": w["c1"],
            "side_px": w["side_px"],
            "score": w["score"],
        }
        for w in wins
    ]


def field_bundle(name: str):
    """
    Returns (survey_field, afm, eval_band, scoring_grid).

    Survey field may be spatially cropped before features.
    Scoring grid is the native full-frame SE grid so locked native window
    indices map correctly to stage coordinates.
    """
    if name == "brass_eval":
        sf = brass_survey("evaluation")
        afm = load_channel(afm_path("brass_eval"), "held_out_afm")
        # Native full-frame grid for scoring locked native indices
        full = load_channel(
            config.package_root("brass")
            / "data"
            / "Brass"
            / "SEM_BSD_AFM"
            / "sem_secondary_electron.tif",
            "survey_se",
        )
        band = eval_row_stage_band(full.grid, 400, 1000)
        return sf, afm, band, full.grid
    if name == "polymer_fine":
        sf = polymer_fine_survey()
        afm = load_channel(afm_path("polymer_fine"), "held_out_afm")
        return sf, afm, None, sf.se_grid
    if name == "wire_60um":
        sf = wire_60_survey()
        afm = load_channel(afm_path("wire_60um"), "held_out_afm")
        return sf, afm, None, sf.se_grid
    raise KeyError(name)


def shift_grid(grid: GridSpec, dx_um: float, dy_um: float) -> GridSpec:
    return GridSpec(
        shape_yx=grid.shape_yx,
        origin_x_um=grid.origin_x_um + dx_um,
        origin_y_um=grid.origin_y_um + dy_um,
        width_um=grid.width_um,
        height_um=grid.height_um,
        x_increasing_with_col=grid.x_increasing_with_col,
        y_increasing_with_row=grid.y_increasing_with_row,
    )


def score_policy(
    windows: List[dict],
    se_grid: GridSpec,
    afm,
    eval_band,
    *,
    dx_um: float = 0.0,
    dy_um: float = 0.0,
    precomputed: Optional[Dict[str, object]] = None,
) -> Dict[str, Any]:
    """Score windows; returns coverage plus scoring_runtime_s (not selector time)."""
    t0 = time.perf_counter()
    grid = shift_grid(se_grid, dx_um, dy_um) if (dx_um or dy_um) else se_grid
    band = eval_band
    if eval_band is not None and (dx_um or dy_um):
        # Keep eval band physically consistent with shifted SE frame
        band = (eval_band[0] + dy_um, eval_band[1] + dy_um)
    if dx_um or dy_um:
        precomputed = None
    out = coverage_on_native_afm(
        windows, grid, afm, eval_row_stage=band, precomputed=precomputed
    )
    out["scoring_runtime_s"] = time.perf_counter() - t0
    out["selector_runtime_s"] = float("nan")  # selection happened at prospective lock
    return out


def run_primary_baselines(
    targets: List[dict],
    out_dir: Path,
) -> List[dict]:
    fields = sorted({r["field"] for r in targets})
    policies = sorted({r["policy"] for r in targets})
    rows = []
    for field in fields:
        sf, afm, band, scoring_grid = field_bundle(field)
        area_win = (sf.side_px * scoring_grid.pitch_y_um) * (sf.side_px * scoring_grid.pitch_x_um)
        se_area = scoring_grid.width_um * scoring_grid.height_um
        for pol in policies:
            wins = group_windows(targets, field, pol)
            if not wins and pol in ("B4_bsd_sum", "B5_bsd_diffmag", "M1_quadrant_evidence"):
                eval_area = scoring_grid.width_um * scoring_grid.height_um
                if field == "brass_eval":
                    eval_area = scoring_grid.width_um * (scoring_grid.height_um * 600 / 1000)
                rows.append(
                    {
                        "field": field,
                        "policy": pol,
                        "status": "NA",
                        "reason": "missing_quadrants",
                        "coverage": float("nan"),
                        "n_proxy": 0,
                        "n_covered": 0,
                        "n_ref_overlap": 0,
                        "n_zero_overlap_windows": 0,
                        "n_partial_windows": 0,
                        "n_full_overlap_windows": 0,
                        "requested_windows": 5,
                        "realized_windows": 0,
                        "requested_area_um2": 5 * area_win,
                        "realized_area_um2": 0.0,
                        "requested_area_fraction_of_eval_region": 5 * area_win / eval_area if eval_area else float("nan"),
                        "requested_area_fraction_of_full_survey": 5 * area_win / se_area if se_area else float("nan"),
                        "placement_label": "NA",
                        "validated_primary": "BLOCKED",
                        "scoring_runtime_s": float("nan"),
                        "selector_runtime_s": float("nan"),
                    }
                )
                continue
            cov = score_policy(wins, scoring_grid, afm, band)
            eval_area = scoring_grid.width_um * scoring_grid.height_um
            # Brass: evaluation region area vs full survey
            if field == "brass_eval":
                eval_area = scoring_grid.width_um * (scoring_grid.height_um * 600 / 1000)
            # Selector time comes from prospective lock rows when present; else NA (never invent)
            sel_times = [
                float(t["selector_runtime_s"])
                for t in targets
                if t["field"] == field
                and t["policy"] == pol
                and t.get("selector_runtime_s") not in (None, "", "nan", "NaN")
            ]
            sel_rt = float(sel_times[0]) if sel_times else float("nan")
            rows.append(
                {
                    "field": field,
                    "policy": pol,
                    "status": cov.get("status"),
                    "reason": cov.get("reason", ""),
                    "coverage": cov.get("coverage", float("nan")),
                    "n_proxy": cov.get("n_proxy", 0),
                    "n_covered": cov.get("n_covered", 0),
                    "n_ref_overlap": cov.get("n_ref_overlap", 0),
                    "n_zero_overlap_windows": cov.get("n_zero_overlap_windows", 0),
                    "n_partial_windows": cov.get("n_partial_windows", 0),
                    "n_full_overlap_windows": cov.get("n_full_overlap_windows", 0),
                    "requested_windows": 5,
                    "realized_windows": len(wins),
                    "requested_area_um2": 5 * area_win,
                    "realized_area_um2": len(wins) * area_win,
                    "requested_area_fraction_of_eval_region": (5 * area_win) / eval_area if eval_area else float("nan"),
                    "requested_area_fraction_of_full_survey": (5 * area_win) / se_area if se_area else float("nan"),
                    "placement_label": cov.get("placement_label", "NA"),
                    "validated_primary": "NA_LIMITED_PLACEMENT",
                    "scoring_runtime_s": cov.get("scoring_runtime_s", float("nan")),
                    "selector_runtime_s": sel_rt,
                }
            )
    path = out_dir / "baseline_comparison.csv"
    _write_csv(path, rows)
    return rows


def run_budget_sensitivity(targets: List[dict], out_dir: Path) -> List[dict]:
    rows = []
    for field in sorted({r["field"] for r in targets}):
        sf, afm, band, scoring_grid = field_bundle(field)
        for pol in sorted({r["policy"] for r in targets if r["field"] == field}):
            wins5 = group_windows(targets, field, pol)
            if not wins5:
                continue
            for k in (1, 2, 3, 4, 5):
                wins = prefix_windows(wins5, k)
                cov = score_policy(wins, scoring_grid, afm, band)
                rows.append(
                    {
                        "field": field,
                        "policy": pol,
                        "K": k,
                        "coverage": cov.get("coverage", float("nan")),
                        "status": cov.get("status"),
                        "realized_windows": len(wins),
                        "placement_label": "conditional_nominal_stage_replay",
                    }
                )
    _write_csv(out_dir / "budget_sensitivity.csv", rows)
    return rows


def run_registration_sensitivity(targets: List[dict], out_dir: Path) -> List[dict]:
    """Fixed displacements only; do not pick maximizing shift."""
    rows = []
    # Focus on primary policies to keep runtime bounded
    focus = ("B0_random", "B1_se_contrast", "M1_quadrant_evidence", "M2_reliability_fusion")
    for field in sorted({r["field"] for r in targets}):
        sf, afm, band, scoring_grid = field_bundle(field)
        for pol in focus:
            wins = group_windows(targets, field, pol)
            if not wins:
                continue
            for d in DISPLACEMENTS_UM:
                for axis, dx, dy in (("none", 0.0, 0.0), ("x", d, 0.0), ("y", 0.0, d)) if d == 0 else (("x", d, 0.0), ("y", 0.0, d), ("xy", d, d)):
                    if d == 0.0 and axis != "none":
                        continue
                    cov = score_policy(wins, scoring_grid, afm, band, dx_um=dx, dy_um=dy)
                    rows.append(
                        {
                            "field": field,
                            "policy": pol,
                            "displacement_um": d,
                            "axis": axis,
                            "dx_um": dx,
                            "dy_um": dy,
                            "coverage": cov.get("coverage", float("nan")),
                            "status": cov.get("status"),
                            "analysis": "primary_prespecified",
                            "note": "prespecified_displacement_not_optimized",
                        }
                    )
            # Extended ± sensitivity (labeled separately; never used to pick best shift)
            for d in (0.5, 1.0, 2.0):
                for axis, dx, dy in (
                    ("x_pos", d, 0.0),
                    ("x_neg", -d, 0.0),
                    ("y_pos", 0.0, d),
                    ("y_neg", 0.0, -d),
                ):
                    cov = score_policy(wins, scoring_grid, afm, band, dx_um=dx, dy_um=dy)
                    rows.append(
                        {
                            "field": field,
                            "policy": pol,
                            "displacement_um": abs(d),
                            "axis": axis,
                            "dx_um": dx,
                            "dy_um": dy,
                            "coverage": cov.get("coverage", float("nan")),
                            "status": cov.get("status"),
                            "analysis": "extended_symmetric_signed",
                            "note": "extended_sensitivity_not_used_for_placement_choice",
                        }
                    )
    _write_csv(out_dir / "registration_sensitivity.csv", rows)
    return rows


def _to_native_windows(wins: List[dict], row_off: int, col_off: int) -> List[dict]:
    """Map crop-local window indices onto the native full-frame scoring grid."""
    out = []
    for w in wins:
        d = dict(w)
        d["y"] = int(w["y"] + row_off)
        d["x"] = int(w["x"] + col_off)
        d["r0"] = int(w["r0"] + row_off)
        d["c0"] = int(w["c0"] + col_off)
        d["r1"] = int(w["r1"] + row_off)
        d["c1"] = int(w["c1"] + col_off)
        out.append(d)
    return out


def run_random_sensitivity(out_dir: Path, n_reps: int = 1000) -> List[dict]:
    """
    1000-rep random policy on corrected crop-local eligibility.

    Selection uses the same survey crop as prospective locking. Scoring uses
    native indices on the full-frame SE grid (matching locked targets.csv).
    """
    rows = []
    for field_name, offset in FIELD_SEED_OFFSET.items():
        sf, afm, band, scoring_grid = field_bundle(field_name)
        row_off = int(sf.native_row_offset)
        col_off = int(sf.native_col_offset)
        ctx = prepare_afm_coverage_context(scoring_grid, afm, band)
        coverages = []
        realized = []
        primary_rep0_windows_native: Optional[List[dict]] = None
        for i in range(n_reps):
            wins_local = select_topk(
                sf.se.astype(float),
                k=5,
                side=sf.side_px,
                allowed_rows=sf.allowed_rows,
                seed=SEED + offset + i,
                random_policy=True,
            )
            wins = _to_native_windows(wins_local, row_off, col_off)
            if i == 0:
                primary_rep0_windows_native = wins
            cov = score_policy(wins, scoring_grid, afm, band, precomputed=ctx)
            c = cov.get("coverage", float("nan"))
            coverages.append(c)
            realized.append(len(wins))
        arr = np.array(coverages, dtype=float)
        finite = arr[np.isfinite(arr)]
        rows.append(
            {
                "field": field_name,
                "n_reps": n_reps,
                "primary_seed": SEED + offset,
                "rep0_coverage": float(arr[0]) if arr.size else float("nan"),
                "median_coverage": float(np.median(finite)) if finite.size else float("nan"),
                "p05_coverage": float(np.percentile(finite, 5)) if finite.size else float("nan"),
                "p95_coverage": float(np.percentile(finite, 95)) if finite.size else float("nan"),
                "mean_realized_budget": float(np.mean(realized)) if realized else float("nan"),
                "min_realized_budget": int(np.min(realized)) if realized else 0,
                "max_realized_budget": int(np.max(realized)) if realized else 0,
                "n_finite": int(finite.size),
                "native_row_offset": row_off,
                "native_col_offset": col_off,
                "placement_label": "conditional_nominal_stage_replay",
                "candidate_geometry": "crop_local_eligibility_native_scoring",
            }
        )
        np.save(out_dir / f"random_coverages_{field_name}.npy", arr)
        if primary_rep0_windows_native is not None:
            (out_dir / f"random_rep0_windows_{field_name}.json").write_text(
                json.dumps(primary_rep0_windows_native, indent=2) + "\n"
            )
    _write_csv(out_dir / "random_policy_results.csv", rows)
    return rows


def build_proposed_vs_random(baseline: List[dict], random_rows: List[dict]) -> List[dict]:
    base_by = {(r["field"], r["policy"]): r for r in baseline}
    rand_by = {r["field"]: r for r in random_rows}
    positions = []
    for field, rr in rand_by.items():
        for pol in (
            "B0_random",
            "B1_se_contrast",
            "M1_quadrant_evidence",
            "M2_reliability_fusion",
        ):
            br = base_by.get((field, pol))
            if not br:
                continue
            cov = br.get("coverage")
            med = rr["median_coverage"]
            p05 = rr["p05_coverage"]
            p95 = rr["p95_coverage"]
            rep0 = rr.get("rep0_coverage", float("nan"))
            vs = "within_or_NA"
            if isinstance(cov, float) and cov == cov:
                if cov > p95:
                    vs = "above_p95"
                elif cov < p05:
                    vs = "below_p05"
            positions.append(
                {
                    "field": field,
                    "policy": pol,
                    "coverage": cov,
                    "random_rep0_primary_seed": rep0,
                    "random_median": med,
                    "random_p05": p05,
                    "random_p95": p95,
                    "vs_random": vs,
                    "note": (
                        "B0_random coverage should match random_rep0 when seeds align"
                        if pol == "B0_random"
                        else "median is distributional; primary B0 is one seeded draw"
                    ),
                }
            )
    return positions


def refuse_overwrite_locked(out_dir: Path, *, force: bool = False) -> None:
    """Refuse to overwrite an existing locked evaluation directory."""
    marker = out_dir / "evaluation_manifest.json"
    if marker.is_file() and not force:
        raise FileExistsError(
            f"Refusing to overwrite locked evaluation dir {out_dir}. "
            "Pass a new output directory or force=True with explicit authorization."
        )


def run_geometry_comparison(out_dir: Path) -> List[dict]:
    """Development-anchored geometry notes + evaluation nominal correlations (LIMITED)."""
    rows = []
    # Brass eval: Gmag vs AFM grad under nominal placement (exploratory)
    sf, afm, band, scoring_grid = field_bundle("brass_eval")
    if sf.quadrants is not None:
        q = quadrant_maps(sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"])
        # Sample AFM onto SE grid via stage (nearest)
        yy, xx = np.indices(sf.se.shape)
        xs, ys = index_to_stage(yy.astype(float), xx.astype(float), sf.se_grid)
        from .coordinates import stage_to_index

        ri, ci = stage_to_index(xs, ys, afm.grid)
        ri = np.clip(np.round(ri).astype(int), 0, afm.array.shape[0] - 1)
        ci = np.clip(np.round(ci).astype(int), 0, afm.array.shape[1] - 1)
        # eval rows only
        r0, r1 = 400, 1000
        mask = np.zeros(sf.se.shape, dtype=bool)
        mask[r0:r1, :] = True
        # AFM extent
        ax0, ax1, ay0, ay1 = afm.grid.stage_extent()
        mask &= (xs >= ax0) & (xs <= ax1) & (ys >= ay0) & (ys <= ay1) & q["valid"]
        gmag_afm = afm_gradient_mag(afm.array, afm.grid.pitch_y_um, afm.grid.pitch_x_um)
        afm_on_se = gmag_afm[ri, ci]
        corr = signed_correlation(q["gmag"], afm_on_se, mask)
        rows.append(
            {
                "field": "brass_eval",
                "comparison": "qmag_vs_afmgrad_nominal",
                "value": corr,
                "status": "LIMITED_EXPLORATORY",
                "directional_geometry": "BLOCKED",
                "note": "orientation AMBIGUOUS; magnitude-only",
            }
        )
        # Orientation remains blocked
        gy, gx = np.gradient(
            np.nan_to_num(afm.array, nan=np.nanmedian(afm.array)),
            afm.grid.pitch_y_um,
            afm.grid.pitch_x_um,
        )
        # Map AFM gradients to SE — skip directional claim
        rows.append(
            {
                "field": "brass_eval",
                "comparison": "signed_orientation",
                "value": float("nan"),
                "status": "BLOCKED",
                "directional_geometry": "BLOCKED",
                "note": "development orientation unresolved; no directional slope claims",
            }
        )

    sf_p, afm_p, _, scoring_grid_p = field_bundle("polymer_fine")
    if sf_p.quadrants is not None:
        q = quadrant_maps(sf_p.quadrants["ne"], sf_p.quadrants["nw"], sf_p.quadrants["se"], sf_p.quadrants["sw"])
        yy, xx = np.indices(sf_p.se.shape)
        xs, ys = index_to_stage(yy.astype(float), xx.astype(float), sf_p.se_grid)
        from .coordinates import stage_to_index

        ri, ci = stage_to_index(xs, ys, afm_p.grid)
        inside = (
            (ri >= 0)
            & (ri < afm_p.array.shape[0] - 1)
            & (ci >= 0)
            & (ci < afm_p.array.shape[1] - 1)
            & q["valid"]
        )
        ri_i = np.clip(np.round(ri).astype(int), 0, afm_p.array.shape[0] - 1)
        ci_i = np.clip(np.round(ci).astype(int), 0, afm_p.array.shape[1] - 1)
        gmag_afm = afm_gradient_mag(afm_p.array, afm_p.grid.pitch_y_um, afm_p.grid.pitch_x_um)
        corr = signed_correlation(q["gmag"], gmag_afm[ri_i, ci_i], inside)
        rows.append(
            {
                "field": "polymer_fine",
                "comparison": "qmag_vs_afmgrad_nominal",
                "value": corr,
                "status": "LIMITED_EXPLORATORY",
                "directional_geometry": "BLOCKED",
                "note": "regionIsCorrelated flags false; nominal stage only",
            }
        )

    rows.append(
        {
            "field": "wire_60um",
            "comparison": "quadrant_geometry",
            "value": float("nan"),
            "status": "NA",
            "directional_geometry": "BLOCKED",
            "note": "no BSD quadrants",
        }
    )

    # Retrospective vendor shape-from-shading vs AFM (never a prospective input)
    rows.extend(_vendor_sfs_rows())

    # Polymer SE/BSD stage-origin offset: metadata-documented LIMIT, no performance-tuned warp
    rows.append(
        {
            "field": "polymer_fine",
            "comparison": "se_bsd_stage_origin_offset",
            "value": float("nan"),
            "status": "LIMITED",
            "directional_geometry": "BLOCKED",
            "note": (
                "Metadata reports ~0.1 µm Y origin offset between SE and BSD; "
                "cross-modal BSD fusion marked LIMITED; no eval-maximizing alignment applied"
            ),
        }
    )
    _write_csv(out_dir / "geometry_comparison.csv", rows)
    return rows


def _vendor_sfs_rows() -> List[dict]:
    """Compare vendor SfS gradient magnitude to AFM where files and support exist."""
    from . import config as cfg

    rows: List[dict] = []
    candidates = [
        (
            "brass_eval",
            cfg.package_root("brass")
            / "data"
            / "Brass"
            / "SEM_BSD_AFM"
            / "height_shape_from_shading_raw.tif",
            "brass_eval",
            (400, 1000),
        ),
        (
            "polymer_fine",
            cfg.package_root("polymer")
            / "data"
            / "Polymer"
            / "fine_area"
            / "SEM_BSD_AFM"
            / "bsd_height_shape_from_shading.tif",
            "polymer_fine",
            None,
        ),
    ]
    for field, sfs_path, afm_key, eval_rows in candidates:
        if not sfs_path.is_file():
            rows.append(
                {
                    "field": field,
                    "comparison": "vendor_shape_from_shading_vs_afmgrad",
                    "value": float("nan"),
                    "status": "NA",
                    "directional_geometry": "NA",
                    "note": f"vendor SfS file missing: {sfs_path.name}",
                }
            )
            continue
        try:
            sfs = load_channel(sfs_path, "vendor_reconstruction")
            afm = load_channel(afm_path(afm_key), "held_out_afm")
        except Exception as exc:  # noqa: BLE001
            rows.append(
                {
                    "field": field,
                    "comparison": "vendor_shape_from_shading_vs_afmgrad",
                    "value": float("nan"),
                    "status": "NA",
                    "directional_geometry": "NA",
                    "note": f"load refused: {exc}",
                }
            )
            continue
        # Map AFM stage centers onto SfS grid; require finite mutual support
        yy, xx = np.indices(afm.array.shape)
        xs, ys = index_to_stage(yy.astype(float), xx.astype(float), afm.grid)
        from .coordinates import stage_to_index

        ri, ci = stage_to_index(xs, ys, sfs.grid)
        inside = (
            (ri >= 0)
            & (ri < sfs.array.shape[0] - 1)
            & (ci >= 0)
            & (ci < sfs.array.shape[1] - 1)
            & np.isfinite(afm.array)
        )
        if eval_rows is not None:
            # Restrict to brass evaluation stage band on AFM via SE full grid
            full = load_channel(
                cfg.package_root("brass")
                / "data"
                / "Brass"
                / "SEM_BSD_AFM"
                / "sem_secondary_electron.tif",
                "survey_se",
            )
            y_lo, y_hi = eval_row_stage_band(full.grid, eval_rows[0], eval_rows[1])
            inside &= (ys >= min(y_lo, y_hi)) & (ys <= max(y_lo, y_hi))
        n_support = int(inside.sum())
        if n_support < 64:
            rows.append(
                {
                    "field": field,
                    "comparison": "vendor_shape_from_shading_vs_afmgrad",
                    "value": float("nan"),
                    "status": "NA",
                    "directional_geometry": "NA",
                    "note": f"insufficient mutual support n={n_support}; placement LIMITED",
                }
            )
            continue
        ri_i = np.clip(np.round(ri).astype(int), 0, sfs.array.shape[0] - 1)
        ci_i = np.clip(np.round(ci).astype(int), 0, sfs.array.shape[1] - 1)
        g_afm = afm_gradient_mag(afm.array, afm.grid.pitch_y_um, afm.grid.pitch_x_um)
        g_sfs = afm_gradient_mag(sfs.array, sfs.grid.pitch_y_um, sfs.grid.pitch_x_um)
        corr = signed_correlation(g_sfs[ri_i, ci_i], g_afm, inside)
        rows.append(
            {
                "field": field,
                "comparison": "vendor_shape_from_shading_vs_afmgrad",
                "value": corr,
                "status": "LIMITED_EXPLORATORY",
                "directional_geometry": "BLOCKED",
                "note": (
                    f"retrospective only; n_support={n_support}; "
                    "nominal placement; not calibrated height; not a prospective feature"
                ),
            }
        )
    rows.append(
        {
            "field": "wire_60um",
            "comparison": "vendor_shape_from_shading_vs_afmgrad",
            "value": float("nan"),
            "status": "NA",
            "directional_geometry": "NA",
            "note": "no vendor SfS product for wire evaluation field",
        }
    )
    return rows


def run_ablation(baseline_rows: List[dict], out_dir: Path) -> List[dict]:
    """Prespecified method comparison table (from baseline results)."""
    rows = []
    for r in baseline_rows:
        rows.append(
            {
                "field": r["field"],
                "method": r["policy"],
                "coverage": r.get("coverage"),
                "status": r.get("status"),
                "ablation_role": r["policy"],
                "note": "prespecified_only_no_eval_tuning",
            }
        )
    _write_csv(out_dir / "ablation_results.csv", rows)
    return rows


def run_failure_cases(baseline_rows: List[dict], out_dir: Path) -> List[dict]:
    rows = []
    for r in baseline_rows:
        if r.get("status") in ("NA", "BLOCKED") or (
            isinstance(r.get("coverage"), float)
            and (r["coverage"] != r["coverage"] or r.get("n_zero_overlap_windows", 0) > 0)
        ):
            rows.append(
                {
                    "field": r["field"],
                    "policy": r["policy"],
                    "issue": r.get("reason") or r.get("status"),
                    "n_zero_overlap_windows": r.get("n_zero_overlap_windows", ""),
                    "validated_primary": r.get("validated_primary"),
                    "detail": "See baseline_comparison; placement LIMITED",
                }
            )
    # Always record known scientific failures
    rows.extend(
        [
            {
                "field": "brass_eval",
                "policy": "geometry_signed",
                "issue": "orientation_AMBIGUOUS",
                "n_zero_overlap_windows": "",
                "validated_primary": "BLOCKED",
                "detail": "Directional geometry refused",
            },
            {
                "field": "brass",
                "policy": "EDS_CuZn_proxy",
                "issue": "insufficient_development_support",
                "n_zero_overlap_windows": "",
                "validated_primary": "NA",
                "detail": "Quantitative EDS hit rule not frozen; development inclusion support inadequate",
            },
            {
                "field": "all",
                "policy": "placement",
                "issue": "LIMITED_nominal_only",
                "n_zero_overlap_windows": "",
                "validated_primary": "NA_LIMITED_PLACEMENT",
                "detail": "No validated quantitative registration for primary metric",
            },
        ]
    )
    _write_csv(out_dir / "failure_cases.csv", rows)
    return rows


def write_window_metrics(targets: List[dict], baseline_rows: List[dict], out_dir: Path) -> None:
    """
    Per-ROI metrics from coverage_on_native_afm window_metrics — not policy-level duplicates.
    """
    rows: List[dict] = []
    fields = sorted({t["field"] for t in targets})
    policies = sorted({t["policy"] for t in targets})
    for field in fields:
        sf, afm, band, scoring_grid = field_bundle(field)
        area_win = (sf.side_px * scoring_grid.pitch_y_um) * (sf.side_px * scoring_grid.pitch_x_um)
        ctx = prepare_afm_coverage_context(scoring_grid, afm, band)
        for pol in policies:
            wins = group_windows(targets, field, pol)
            if not wins:
                continue
            cov = coverage_on_native_afm(
                wins, scoring_grid, afm, eval_row_stage=band, precomputed=ctx
            )
            per = {m.get("rank"): m for m in cov.get("window_metrics", [])}
            n_proxy = int(cov.get("n_proxy") or 0)
            for w in wins:
                wm = per.get(w["rank"], {})
                n_proxy_win = int(wm.get("n_proxy_in_window") or 0)
                rows.append(
                    {
                        "field": field,
                        "policy": pol,
                        "rank": w["rank"],
                        "region_id": f"{field}:{pol}:r{w['rank']}",
                        "r0": w["r0"],
                        "c0": w["c0"],
                        "r1": w["r1"],
                        "c1": w["c1"],
                        "side_px": w["side_px"],
                        "score": w["score"],
                        "n_native_afm_samples": wm.get("n_native_afm_in_window", 0),
                        "requested_area_um2": wm.get("requested_area_um2", area_win),
                        "frac_physical_afm_support": wm.get("frac_physical_afm_support", float("nan")),
                        "n_high_relief_proxy_samples": n_proxy_win,
                        "coverage_contribution": (
                            float(n_proxy_win / n_proxy) if n_proxy > 0 else float("nan")
                        ),
                        "observability": wm.get("observability", "unknown"),
                        "placement_limitations": cov.get(
                            "placement_label", "conditional_nominal_stage_replay"
                        ),
                        "policy_coverage_reference_only": next(
                            (
                                br.get("coverage")
                                for br in baseline_rows
                                if br["field"] == field and br["policy"] == pol
                            ),
                            float("nan"),
                        ),
                        "policy_status": cov.get("status", ""),
                    }
                )
    _write_csv(out_dir / "window_metrics.csv", rows)


def _write_csv(path: Path, rows: List[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
