"""Prospective target selection with path isolation. No AFM/EDS."""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from . import config
from .access_control import AccessDenied, assert_allowed_paths, is_forbidden_name
from .coordinates import index_to_stage
from .fields import SurveyField, brass_survey, polymer_fine_survey, wire_60_survey
from .policies import build_policy_maps
from .protocol import SEED, sha256_bytes, sha256_file
from .recommendations import batch_recommendations
from .selection import select_topk


FIELD_SEED_OFFSET = {
    "brass_eval": 0,
    "polymer_fine": 100,
    "wire_60um": 200,
}

POLICY_ORDER = [
    "B0_random",
    "B1_se_contrast",
    "B2_se_gradient",
    "B3_se_texture",
    "B4_bsd_sum",
    "B5_bsd_diffmag",
    "M1_quadrant_evidence",
    "M2_reliability_fusion",
]


def survey_allow_roots(field: SurveyField) -> List[Path]:
    """Directory roots that may contain prospective inputs for this field."""
    # Parent of SE path is the modality folder
    # Reconstruct from known package layouts without exposing AFM files via glob
    if field.name.startswith("brass"):
        return [config.package_root("brass") / "data" / "Brass" / "SEM_BSD_AFM"]
    if field.name == "polymer_fine":
        return [config.package_root("polymer") / "data" / "Polymer" / "fine_area" / "SEM_BSD_AFM"]
    if field.name == "wire_60um":
        return [config.package_root("wire") / "data" / "Superconducting_Wire" / "AFM_SEM_EDS"]
    raise KeyError(field.name)


def allowed_survey_paths(field: SurveyField) -> List[Path]:
    roots = survey_allow_roots(field)
    root = roots[0]
    if field.name.startswith("brass"):
        names = [
            "sem_secondary_electron.tif",
            "bsd_NE.tif",
            "bsd_NW.tif",
            "bsd_SE.tif",
            "bsd_SW.tif",
            "sem_secondary_electron.json",
        ]
    elif field.name == "polymer_fine":
        names = [
            "sem_se_15kV.tif",
            "bsd_ne.tif",
            "bsd_nw.tif",
            "bsd_se.tif",
            "bsd_sw.tif",
            "sem_se_15kV.json",
        ]
    elif field.name == "wire_60um":
        names = ["se_60um_4000px.tif", "se_60um_4000px.json"]
    else:
        raise KeyError(field.name)
    paths = [root / n for n in names]
    return assert_allowed_paths(paths, roots)


def assert_no_forbidden_in_manifest(paths: List[Path]) -> None:
    for p in paths:
        if is_forbidden_name(p):
            raise AccessDenied(f"Forbidden in manifest: {p}")
        if p.is_symlink():
            raise AccessDenied(f"Symlink in manifest: {p}")


def window_stage_box(win: dict, grid) -> Dict[str, float]:
    rows = np.array([win["r0"], win["r1"] - 1], dtype=float)
    cols = np.array([win["c0"], win["c1"] - 1], dtype=float)
    xs, ys = [], []
    for r in rows:
        for c in cols:
            x, y = index_to_stage(np.array([r]), np.array([c]), grid)
            xs.append(float(x[0]))
            ys.append(float(y[0]))
    return {
        "x0_um": min(xs) - 0.5 * grid.pitch_x_um,
        "x1_um": max(xs) + 0.5 * grid.pitch_x_um,
        "y0_um": min(ys) - 0.5 * grid.pitch_y_um,
        "y1_um": max(ys) + 0.5 * grid.pitch_y_um,
    }


def run_field_policies(
    field: SurveyField,
    *,
    k: int = 5,
    policies: Optional[List[str]] = None,
) -> Tuple[List[dict], List[dict], Dict[str, Any]]:
    """Return target rows, recommendations, and manifest fragment."""
    paths = allowed_survey_paths(field)
    assert_no_forbidden_in_manifest(paths)
    if not field.split_cropped_before_features and field.allowed_rows is not None:
        raise RuntimeError(
            f"{field.name}: split not cropped before features — refusing leaky prospective run"
        )
    maps = build_policy_maps(field.se, field.quadrants)
    has_bsd = field.quadrants is not None
    policies = policies or POLICY_ORDER
    targets: List[dict] = []
    recs: List[dict] = []
    unavailable: List[str] = []
    row_off = int(field.native_row_offset)
    col_off = int(field.native_col_offset)

    # Evidence maps for recommendations (pixel-level on crop)
    evidence_maps = {
        "se_contrast": maps.get("B1_se_contrast"),
        "se_gradient": maps.get("B2_se_gradient"),
        "se_texture": maps.get("B3_se_texture"),
        "bsd_sum": maps.get("B4_bsd_sum"),
        "bsd_diffmag": maps.get("B5_bsd_diffmag"),
    }

    def to_native(w: dict) -> dict:
        """Restore native full-frame indices after crop-local selection."""
        return {
            **w,
            "y": int(w["y"] + row_off),
            "x": int(w["x"] + col_off),
            "r0": int(w["r0"] + row_off),
            "c0": int(w["c0"] + col_off),
            "r1": int(w["r1"] + row_off),
            "c1": int(w["c1"] + col_off),
            "y_local": int(w["y"]),
            "x_local": int(w["x"]),
            "r0_local": int(w["r0"]),
            "c0_local": int(w["c0"]),
            "r1_local": int(w["r1"]),
            "c1_local": int(w["c1"]),
        }

    selection_timings: Dict[str, float] = {}
    for pol in policies:
        t_sel0 = time.perf_counter()
        if pol == "B0_random":
            wins_local = select_topk(
                field.se.astype(float),
                k=k,
                side=field.side_px,
                allowed_rows=field.allowed_rows,
                seed=SEED + FIELD_SEED_OFFSET[field.name],
                random_policy=True,
            )
            score_note = "random"
        elif pol in ("B4_bsd_sum", "B5_bsd_diffmag", "M1_quadrant_evidence") and not has_bsd:
            unavailable.append(pol)
            continue
        elif pol not in maps and pol != "B0_random":
            unavailable.append(pol)
            continue
        else:
            score = maps[pol]
            wins_local = select_topk(
                score,
                k=k,
                side=field.side_px,
                allowed_rows=field.allowed_rows,
                seed=SEED,
                random_policy=False,
            )
            score_note = pol
        selection_timings[pol] = time.perf_counter() - t_sel0

        # Stage boxes use crop-local indices on the cropped grid
        for w in wins_local:
            box = window_stage_box(w, field.se_grid)
            wn = to_native(w)
            targets.append(
                {
                    "field": field.name,
                    "policy": pol,
                    "rank": wn["rank"],
                    "y": wn["y"],
                    "x": wn["x"],
                    "r0": wn["r0"],
                    "c0": wn["c0"],
                    "r1": wn["r1"],
                    "c1": wn["c1"],
                    "y_local": wn["y_local"],
                    "x_local": wn["x_local"],
                    "r0_local": wn["r0_local"],
                    "c0_local": wn["c0_local"],
                    "r1_local": wn["r1_local"],
                    "c1_local": wn["c1_local"],
                    "native_row_offset": row_off,
                    "side_px": wn["side_px"],
                    "score": wn["score"],
                    "requested_budget": k,
                    "realized_in_policy": len(wins_local),
                    "permitted_evidence": score_note,
                    "selector_runtime_s": selection_timings[pol],
                    "region_id": f"{field.name}:{pol}:r{wn['rank']}",
                    **{f"stage_{kk}": vv for kk, vv in box.items()},
                }
            )
        recs.extend(
            batch_recommendations(
                field=field.name,
                policy=pol,
                windows=wins_local,
                grid=field.se_grid,
                score_maps={k: v for k, v in evidence_maps.items() if v is not None},
                has_bsd=has_bsd,
            )
        )

    manifest = {
        "field": field.name,
        "allowed_paths": [str(p) for p in paths],
        "path_sha256": {str(p): sha256_file(p) for p in paths if p.suffix.lower() in {".tif", ".tiff", ".npy"}},
        "has_bsd": has_bsd,
        "unavailable_policies": unavailable,
        "shape_yx": list(field.se.shape),
        "native_shape_yx": list(field.native_shape_yx) if field.native_shape_yx else list(field.se.shape),
        "native_row_offset": row_off,
        "native_col_offset": col_off,
        "split_cropped_before_features": field.split_cropped_before_features,
        "side_px": field.side_px,
        "allowed_rows": list(field.allowed_rows) if field.allowed_rows else None,
        "isolation": {
            "symlink_rejected": True,
            "forbidden_name_check": True,
            "allow_root_enforced": True,
            "afm_eds_not_passed_to_policies": True,
        },
        "selector_runtime_s_by_policy": selection_timings,
    }
    return targets, recs, manifest


def load_evaluation_survey_fields() -> List[SurveyField]:
    return [brass_survey("evaluation"), polymer_fine_survey(), wire_60_survey()]


def write_prospective_outputs(out_dir: Path) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    all_targets: List[dict] = []
    all_recs: List[dict] = []
    manifests: List[dict] = []
    for field in load_evaluation_survey_fields():
        t, r, m = run_field_policies(field, k=5)
        all_targets.extend(t)
        all_recs.extend(r)
        manifests.append(m)

    # CSV
    import csv

    csv_path = out_dir / "targets.csv"
    if all_targets:
        keys = list(all_targets[0].keys())
        with csv_path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(all_targets)
    else:
        csv_path.write_text("")

    manifest_path = out_dir / "input_manifest.json"
    manifest_path.write_text(json.dumps({"fields": manifests}, indent=2, sort_keys=True) + "\n")

    rec_path = out_dir / "recommendations.json"
    rec_path.write_text(json.dumps(all_recs, indent=2, sort_keys=True) + "\n")

    # Lock random sensitivity seed schedule (1000 reps) before scoring
    schedule = {
        "n_reps": 1000,
        "base_seed": SEED,
        "field_offsets": FIELD_SEED_OFFSET,
        "seed_for_rep": "SEED + field_offset + rep_index",
        "note": "Complete deterministic schedule frozen before evaluation references",
    }
    (out_dir / "random_seed_schedule.json").write_text(
        json.dumps(schedule, indent=2, sort_keys=True) + "\n"
    )

    hashes = {}
    for name in ("targets.csv", "input_manifest.json", "recommendations.json", "random_seed_schedule.json"):
        p = out_dir / name
        hashes[name] = sha256_file(p)
    hash_path = out_dir / "target_hashes.json"
    hash_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    hashes["target_hashes.json"] = sha256_file(hash_path)
    hash_path.write_text(json.dumps(hashes, indent=2, sort_keys=True) + "\n")
    return hashes
