"""Sidecar parsing. Unknown fields stay unknown."""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from .coordinates import GridSpec


def load_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text())


def _region(meta: Dict[str, Any]) -> Dict[str, Any]:
    for key in ("region_info", "source_region_info", "region"):
        if isinstance(meta.get(key), dict):
            return meta[key]
    return {}


def shape_from_meta(meta: Dict[str, Any]) -> Optional[Tuple[int, int]]:
    if "shape_yx" in meta and isinstance(meta["shape_yx"], list):
        return int(meta["shape_yx"][0]), int(meta["shape_yx"][1])
    if "shape" in meta and isinstance(meta["shape"], list) and len(meta["shape"]) >= 2:
        return int(meta["shape"][0]), int(meta["shape"][1])
    return None


def _axis_flags(meta: Dict[str, Any], region: Dict[str, Any]) -> Tuple[bool, bool]:
    """
    Infer whether stage x increases with column / y with row.
    Prefer explicit flags; otherwise use display_origin heuristics; default UL → both True.
    """
    if "x_increasing_with_col" in meta:
        x_inc = bool(meta["x_increasing_with_col"])
    else:
        x_inc = True
    if "y_increasing_with_row" in meta:
        y_inc = bool(meta["y_increasing_with_row"])
    else:
        disp = str(meta.get("display_origin", region.get("displayOrigin", "UL"))).upper()
        # UL: row increases downward; if stage y increases downward, y_inc True.
        # If metadata says stage Y increases upward with UL display, y_inc False.
        if "y_increasing_down" in meta:
            y_inc = bool(meta["y_increasing_down"])
        elif disp in {"LL", "LR"}:
            y_inc = False
        else:
            y_inc = True
    return x_inc, y_inc


def grid_from_meta(meta: Dict[str, Any], shape_fallback: Tuple[int, int] | None = None) -> GridSpec:
    region = _region(meta)
    shape = shape_from_meta(meta) or shape_fallback
    if shape is None:
        raise ValueError("shape unknown")
    if "scan_width_um" in meta and "scan_height_um" in meta:
        width = float(meta["scan_width_um"])
        height = float(meta["scan_height_um"])
        ox = float(meta.get("region_origin_x_um", region.get("regionXOrigin", float("nan"))))
        oy = float(meta.get("region_origin_y_um", region.get("regionYOrigin", float("nan"))))
        if "region_origin_x_um" in meta:
            ox = float(meta["region_origin_x_um"])
        if "region_origin_y_um" in meta:
            oy = float(meta["region_origin_y_um"])
    else:
        width = float(region.get("regionWidth", float("nan")))
        height = float(region.get("regionHeight", float("nan")))
        ox = float(region.get("regionXOrigin", float("nan")))
        oy = float(region.get("regionYOrigin", float("nan")))

    for name, val in (("origin_x", ox), ("origin_y", oy), ("width", width), ("height", height)):
        if not math.isfinite(val):
            raise ValueError(f"nonfinite physical geometry: {name}={val}")
    if width <= 0 or height <= 0:
        raise ValueError(f"non-positive physical extent: width={width}, height={height}")

    x_inc, y_inc = _axis_flags(meta, region)
    return GridSpec(
        shape_yx=shape,
        origin_x_um=ox,
        origin_y_um=oy,
        width_um=width,
        height_um=height,
        x_increasing_with_col=x_inc,
        y_increasing_with_row=y_inc,
    )


def correlation_flag(meta: Dict[str, Any]) -> Any:
    if "region_is_correlated_flag" in meta:
        return meta["region_is_correlated_flag"]
    region = _region(meta)
    if "regionIsCorrelated" in region:
        return region["regionIsCorrelated"]
    return "unknown"


def units_of(meta: Dict[str, Any]) -> Any:
    return meta.get("units", meta.get("signal_units", "unknown"))
