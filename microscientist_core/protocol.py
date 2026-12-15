"""Protocol freeze helpers. Never overwrite an existing freeze silently."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

from .config import PROJECT_ROOT

SEED = 20261215


def window_side_px(se_shape_yx: tuple[int, int]) -> int:
    return max(32, min(se_shape_yx) // 20)


def default_protocol() -> Dict[str, Any]:
    return {
        "name": "microscientist_protocol_freeze_v1",
        "seed": SEED,
        "coordinate_convention": {
            "pixel_sampling": "pixel_center",
            "stage_units": "um",
            "index_order": "row_y_col_x",
            "display_origin_note": "wire sidecars report display_origin UL; stage extents come from regionXOrigin/regionYOrigin and regionWidth/regionHeight",
        },
        "splits": {
            "brass": {
                "se_grid_yx": [1000, 1000],
                "development_rows_half_open": [0, 400],
                "evaluation_rows_half_open": [400, 1000],
                "window_side_px": 50,
            },
            "polymer_broad": {
                "role": "development_only",
                "window_side_px": 50,
            },
            "polymer_fine": {
                "role": "evaluation_only",
                "window_side_px": 50,
            },
            "wire_60um": {
                "role": "evaluation_only",
                "se_grid_yx": [4000, 4000],
                "window_side_px": 200,
            },
        },
        "exclusions": [
            "wire_20um_acquisition_files",
            "wire_700um_experiment",
            "brass_survey_unpaired",
        ],
        "wire_nested_interpretation": (
            "Native 60 um field remains intact including pixels covering the "
            "nested 20 um stage location. No pixels from the 20 um acquisition "
            "files enter scores."
        ),
        "budget": {
            "K": 5,
            "window": "exact half-open square",
            "side_formula": "max(32, min(full_native_SE_shape)//20) before cropping",
            "suppression": "Chebyshev center separation strictly greater than 5*half_width",
            "tie_break": "prefer smaller row, then smaller col, then smaller policy score rank id",
        },
        "policies": {
            "random": {"allowed_inputs": ["survey_se", "survey_stage_metadata"]},
            "se_contrast": {"allowed_inputs": ["survey_se", "survey_stage_metadata"]},
            "quadrant_evidence": {
                "allowed_inputs": [
                    "survey_se",
                    "bsd_quadrants",
                    "survey_stage_metadata",
                ],
                "unavailable_on": ["wire_60um"],
            },
            "random_sensitivity_repeats": 1000,
        },
        "forbidden_prospective_inputs": [
            "held_out_afm",
            "held_out_eds",
            "fire",
            "vendor_shape_from_shading",
            "vendor_composition",
            "feature_aligned_afm",
            "afm_overlap_masks",
            "sponsor_landmark",
            "registration_assessment_with_held_out",
        ],
        "metrics": {
            "primary": (
                "coverage of held-out top-decile AFM gradient proxy inside "
                "valid evaluation overlap by union of requested windows"
            ),
            "phase1_note": "Phase 1 does not compute evaluation scores",
        },
        "normalization": {
            "rule": "fit statistics only on development or use predefined per-survey normalization; never pool across splits"
        },
        "registration_validation": {
            "compare": ["nominal_stage", "independent_development_estimate"],
            "sponsor_landmark": "reference_only_if_development_safe_else_defer",
            "do_not_use_evaluation_to_select_transform": True,
        },
        "failure_conditions": [
            "no_overlap",
            "unresolved_quadrant_orientation",
            "missing_quadrants",
            "uncalibrated_fire_as_modulus",
            "unusable_placement",
            "empty_proxy",
        ],
    }


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_protocol_freeze(
    path: Path | None = None, overwrite: bool = False
) -> Dict[str, Any]:
    path = path or (PROJECT_ROOT / "splits" / "protocol_freeze.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = default_protocol()
    text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    digest = sha256_bytes(text.encode("utf-8"))
    payload_with_hash = dict(payload)
    payload_with_hash["content_sha256_of_canonical_json_without_this_field"] = digest
    # Store canonical body without the hash field for reproducibility.
    if path.exists() and not overwrite:
        existing = json.loads(path.read_text())
        return {
            "path": str(path),
            "created": False,
            "sha256": existing.get("freeze_sha256"),
            "note": "existing freeze preserved",
        }
    out = dict(payload)
    out["freeze_sha256"] = digest
    path.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n")
    return {"path": str(path), "created": True, "sha256": digest}


def load_protocol_freeze(path: Path | None = None) -> Dict[str, Any]:
    path = path or (PROJECT_ROOT / "splits" / "protocol_freeze.json")
    return json.loads(path.read_text())


def verify_freeze_hash(path: Path | None = None) -> bool:
    path = path or (PROJECT_ROOT / "splits" / "protocol_freeze.json")
    obj = json.loads(path.read_text())
    stored = obj.pop("freeze_sha256", None)
    canonical = json.dumps(obj, indent=2, sort_keys=True) + "\n"
    return stored == sha256_bytes(canonical.encode("utf-8"))


def rows_in_split(row: int, half_open: tuple[int, int]) -> bool:
    return half_open[0] <= row < half_open[1]


def window_contained(
    center_y: int,
    center_x: int,
    side: int,
    allowed_rows: tuple[int, int] | None,
    shape_yx: tuple[int, int],
) -> bool:
    """Half-open window [cy-side//2, cy-side//2+side) must lie in split and image."""
    half = side // 2
    r0 = center_y - half
    c0 = center_x - half
    r1 = r0 + side
    c1 = c0 + side
    if r0 < 0 or c0 < 0 or r1 > shape_yx[0] or c1 > shape_yx[1]:
        return False
    if allowed_rows is not None:
        if r0 < allowed_rows[0] or r1 > allowed_rows[1]:
            return False
    return True
