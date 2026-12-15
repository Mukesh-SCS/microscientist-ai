"""Discover open-format channels under transferred package roots."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List

from . import config
from .metadata import correlation_flag, load_json, shape_from_meta, units_of
from .protocol import sha256_file


OPEN_SUFFIXES = {".tif", ".tiff", ".npy", ".json", ".png", ".md", ".ipynb", ".webp"}


def classify_role(rel: str, name: str) -> Dict[str, Any]:
    lower = name.lower()
    path_l = rel.lower().replace("\\", "/")
    role = "unknown"
    prospective = False
    scoring = False
    derived = False
    modality = "unknown"
    field = "unknown"
    material = "unknown"

    if "brass" in path_l:
        material = "brass"
    elif "polymer" in path_l:
        material = "polymer"
    elif "superconducting" in path_l or "wire" in path_l:
        material = "wire"

    if "/broad_area/" in path_l:
        field = "polymer_broad"
    elif "/fine_area/" in path_l:
        field = "polymer_fine"
    elif "optional_survey" in path_l or "survey" in lower:
        field = "brass_survey"
    elif "20um" in lower:
        field = "wire_20um"
    elif "700um" in lower:
        field = "wire_700um"
    elif "60um" in lower or (material == "wire" and "afm_sem_eds" in path_l):
        field = "wire_60um"
    elif material == "brass" and "sem_bsd_afm" in path_l:
        field = "brass_main"
    elif material == "brass" and "/eds/" in path_l:
        field = "brass_main"

    if lower.startswith("sem_") or lower.startswith("se_"):
        modality = "SE"
        role = "survey_se"
        prospective = field not in {"brass_survey", "wire_700um", "wire_20um"}
    if lower.startswith("bsd_ne") or lower.startswith("bsd_nw") or lower.startswith("bsd_se") or lower.startswith("bsd_sw"):
        # southeast BSD is not secondary electron
        modality = "BSD_quadrant"
        role = "bsd_quadrant"
        prospective = field in {"brass_main", "polymer_fine", "polymer_broad"}
    if "composition" in lower:
        modality = "BSD_composition"
        role = "vendor_reconstruction"
        derived = True
        scoring = False
        prospective = False
    if "shape_from_shading" in lower or "bsd_height" in lower:
        modality = "BSD_height_recon"
        role = "vendor_reconstruction"
        derived = True
        prospective = False
    if lower.startswith("afm_") or "topography" in lower and "afm" in lower:
        modality = "AFM"
        role = "held_out_afm"
        scoring = True
        prospective = False
        if "feature_aligned" in lower:
            derived = True
            role = "held_out_afm_aligned"
    if lower.startswith("fire_"):
        modality = "FIRE"
        role = "held_out_fire"
        prospective = False
        scoring = False
    if lower.startswith("eds_") or "element_map" in lower or "spectral" in lower:
        modality = "EDS"
        role = "held_out_eds"
        prospective = False
        scoring = True
    if "overlap_mask" in lower:
        role = "scoring_mask"
        derived = True
        prospective = False
        scoring = True
    if "native_experiment" in path_l or lower.endswith(".fsexp"):
        role = "proprietary_container"
        prospective = False

    eligibility = "none"
    if field == "brass_main":
        eligibility = "brass_dev_and_eval_split"
    elif field == "polymer_broad":
        eligibility = "development_only"
    elif field == "polymer_fine":
        eligibility = "evaluation_only"
    elif field == "wire_60um":
        eligibility = "evaluation_only"
    elif field in {"wire_20um", "wire_700um", "brass_survey"}:
        eligibility = "excluded_from_evaluation"

    return {
        "material": material,
        "field": field,
        "modality": modality,
        "role": role,
        "native_or_derived": "derived" if derived else "native",
        "prospective_allowed": prospective,
        "scoring_allowed": scoring,
        "eligibility": eligibility,
    }


def inventory_package(material: str) -> List[Dict[str, Any]]:
    root = config.package_root(material)
    rows: List[Dict[str, Any]] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in OPEN_SUFFIXES and path.suffix.lower() != ".fsexp":
            continue
        if path.is_symlink():
            continue
        rel = str(path.relative_to(root)).replace("\\", "/")
        info = classify_role(rel, path.name)
        meta_path = path.with_suffix(".json")
        meta: Dict[str, Any] = {}
        if meta_path.is_file() and path.suffix.lower() in {".tif", ".tiff", ".npy"}:
            try:
                meta = load_json(meta_path)
            except Exception as exc:  # noqa: BLE001
                meta = {"_load_error": str(exc)}
        shape = shape_from_meta(meta) if meta else None
        row = {
            "material": info["material"],
            "package_root": str(root),
            "relative_path": rel,
            "absolute_path": str(path),
            "suffix": path.suffix.lower(),
            "bytes": path.stat().st_size,
            "sha256": sha256_file(path) if path.suffix.lower() != ".fsexp" else "skipped_fsexp",
            "field": info["field"],
            "modality": info["modality"],
            "role": info["role"],
            "native_or_derived": info["native_or_derived"],
            "prospective_allowed": info["prospective_allowed"],
            "scoring_allowed": info["scoring_allowed"],
            "eligibility": info["eligibility"],
            "units": units_of(meta) if meta else "unknown",
            "shape_yx": list(shape) if shape else None,
            "correlation_flag": correlation_flag(meta) if meta else "unknown",
            "sidecar": str(meta_path.relative_to(root)) if meta_path.is_file() else None,
        }
        # Physical extent from sidecar when present
        if meta:
            from .metadata import grid_from_meta

            try:
                if shape is not None:
                    g = grid_from_meta(meta, shape)
                    row.update(
                        {
                            "origin_x_um": g.origin_x_um,
                            "origin_y_um": g.origin_y_um,
                            "width_um": g.width_um,
                            "height_um": g.height_um,
                            "pitch_x_nm": g.pitch_x_um * 1000.0,
                            "pitch_y_nm": g.pitch_y_um * 1000.0,
                        }
                    )
            except Exception:
                row.update(
                    {
                        "origin_x_um": "unknown",
                        "origin_y_um": "unknown",
                        "width_um": "unknown",
                        "height_um": "unknown",
                        "pitch_x_nm": "unknown",
                        "pitch_y_nm": "unknown",
                    }
                )
        rows.append(row)
    return rows


def write_inventory_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("")
        return
    keys = sorted({k for r in rows for k in r})
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
