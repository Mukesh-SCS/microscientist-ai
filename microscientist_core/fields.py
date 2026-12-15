"""Field path helpers and survey-only loaders."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from . import config
from .loader import crop_rows, load_channel
from .coordinates import GridSpec


@dataclass
class SurveyField:
    name: str
    se: np.ndarray
    se_grid: GridSpec
    allowed_rows: Optional[Tuple[int, int]]
    side_px: int
    quadrants: Optional[Dict[str, np.ndarray]] = None
    role_note: str = ""
    # Add to local crop indices to recover native full-frame row/col indices
    native_row_offset: int = 0
    native_col_offset: int = 0
    native_shape_yx: Optional[Tuple[int, int]] = None
    # When True, arrays were cropped before feature extraction (no split leakage)
    split_cropped_before_features: bool = False


def _require_coaligned(se_grid: GridSpec, other_shape: Tuple[int, int], label: str) -> None:
    if tuple(se_grid.shape_yx) != tuple(other_shape):
        raise ValueError(
            f"{label} shape {other_shape} != SE shape {se_grid.shape_yx}; "
            "same-size alone does not prove registration — refusing silent align"
        )


def brass_survey(split: str) -> SurveyField:
    base = config.package_root("brass") / "data" / "Brass" / "SEM_BSD_AFM"
    se = load_channel(base / "sem_secondary_electron.tif", "survey_se")
    quads = {
        "ne": load_channel(base / "bsd_NE.tif").array,
        "nw": load_channel(base / "bsd_NW.tif").array,
        "se": load_channel(base / "bsd_SE.tif").array,
        "sw": load_channel(base / "bsd_SW.tif").array,
    }
    for k, v in quads.items():
        _require_coaligned(se.grid, v.shape, f"bsd_{k}")

    native_shape = tuple(se.array.shape)
    if split == "development":
        rows = (0, 400)
        se_c = crop_rows(se, 0, 400)
        quads_c = {k: v[0:400, :] for k, v in quads.items()}
        return SurveyField(
            "brass_dev",
            se_c.array,
            se_c.grid,
            None,  # entire crop is eligible
            50,
            quads_c,
            "development",
            native_row_offset=0,
            native_shape_yx=native_shape,
            split_cropped_before_features=True,
        )
    if split == "evaluation":
        # CRITICAL: crop before feature extraction / percentile normalization
        rows = (400, 1000)
        se_c = crop_rows(se, rows[0], rows[1])
        quads_c = {k: v[rows[0] : rows[1], :] for k, v in quads.items()}
        return SurveyField(
            "brass_eval",
            se_c.array,
            se_c.grid,
            None,  # eligibility on crop; restore native rows via native_row_offset
            50,
            quads_c,
            "evaluation",
            native_row_offset=rows[0],
            native_shape_yx=native_shape,
            split_cropped_before_features=True,
        )
    raise ValueError(split)


def polymer_broad_survey() -> SurveyField:
    base = config.package_root("polymer") / "data" / "Polymer" / "broad_area" / "SEM_BSD_AFM"
    se = load_channel(base / "sem_se_broad.tif", "survey_se")
    quads = {
        "ne": load_channel(base / "bsd_ne_broad.tif").array,
        "nw": load_channel(base / "bsd_nw_broad.tif").array,
        "se": load_channel(base / "bsd_se_broad.tif").array,
        "sw": load_channel(base / "bsd_sw_broad.tif").array,
    }
    for k, v in quads.items():
        _require_coaligned(se.grid, v.shape, f"bsd_{k}")
    return SurveyField(
        "polymer_broad",
        se.array,
        se.grid,
        None,
        50,
        quads,
        "development",
        native_shape_yx=tuple(se.array.shape),
        split_cropped_before_features=True,
    )


def polymer_fine_survey() -> SurveyField:
    base = config.package_root("polymer") / "data" / "Polymer" / "fine_area" / "SEM_BSD_AFM"
    se = load_channel(base / "sem_se_15kV.tif", "survey_se")
    # Load BSD with own sidecars; require matching shape AND stage origin within 1 nm
    quads_ch = {
        "ne": load_channel(base / "bsd_ne.tif"),
        "nw": load_channel(base / "bsd_nw.tif"),
        "se": load_channel(base / "bsd_se.tif"),
        "sw": load_channel(base / "bsd_sw.tif"),
    }
    offsets = []
    for k, ch in quads_ch.items():
        _require_coaligned(se.grid, ch.array.shape, f"bsd_{k}")
        dx = ch.grid.origin_x_um - se.grid.origin_x_um
        dy = ch.grid.origin_y_um - se.grid.origin_y_um
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            offsets.append((k, dx, dy))
    quads = {k: ch.array for k, ch in quads_ch.items()}
    # Same array size ≠ certified registration. Document stage offset; use SE grid for windows.
    note = "evaluation"
    if offsets:
        note = (
            "evaluation; SE/BSD stage origin offset detected "
            + "; ".join(f"{k}:dx={dx:.6f},dy={dy:.6f}um" for k, dx, dy in offsets)
            + " — BSD evidence LIMITED; not treated as certified co-registration"
        )
    return SurveyField(
        "polymer_fine",
        se.array,
        se.grid,
        None,
        50,
        quads,
        note,
        native_shape_yx=tuple(se.array.shape),
        split_cropped_before_features=True,
    )


def wire_60_survey() -> SurveyField:
    base = config.package_root("wire") / "data" / "Superconducting_Wire" / "AFM_SEM_EDS"
    se = load_channel(base / "se_60um_4000px.tif", "survey_se")
    return SurveyField(
        "wire_60um",
        se.array,
        se.grid,
        None,
        200,
        None,
        "evaluation_no_bsd",
        native_shape_yx=tuple(se.array.shape),
        split_cropped_before_features=True,
    )


def afm_path(field: str) -> Path:
    if field.startswith("brass"):
        return config.package_root("brass") / "data" / "Brass" / "SEM_BSD_AFM" / "afm_height_trace_acquired.tif"
    if field == "polymer_fine":
        return config.package_root("polymer") / "data" / "Polymer" / "fine_area" / "SEM_BSD_AFM" / "afm_topography_trace.tif"
    if field == "polymer_broad":
        return config.package_root("polymer") / "data" / "Polymer" / "broad_area" / "SEM_BSD_AFM" / "afm_topography_trace.tif"
    if field == "wire_60um":
        return config.package_root("wire") / "data" / "Superconducting_Wire" / "AFM_SEM_EDS" / "afm_topography_retrace_60um_500px.tif"
    raise KeyError(field)
