"""Load open-format arrays with sidecar grids. Crop helpers for development."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np
import tifffile

from .coordinates import GridSpec
from .metadata import grid_from_meta, load_json


@dataclass
class ChannelData:
    path: Path
    array: np.ndarray
    grid: GridSpec
    meta: dict
    role: str = "unknown"


def read_array(path: Path) -> np.ndarray:
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        arr = tifffile.imread(path)
    elif path.suffix.lower() == ".npy":
        arr = np.load(path, allow_pickle=False)
    else:
        raise ValueError(f"Unsupported array type: {path}")
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and "spectral" in path.name.lower():
        # Spectral cubes: energy is not a spatial axis
        return arr
    raise ValueError(
        f"Expected 2-D array (or *spectral* 3-D cube), got ndim={arr.ndim} shape={arr.shape} for {path.name}"
    )


def load_channel(path: Path, role: str = "unknown") -> ChannelData:
    path = Path(path)
    arr = read_array(path)
    meta_path = path.with_suffix(".json")
    meta = load_json(meta_path) if meta_path.is_file() else {}
    if arr.ndim == 2:
        grid = grid_from_meta(meta, arr.shape)
        if tuple(grid.shape_yx) != tuple(arr.shape):
            raise ValueError(
                f"Shape mismatch {path.name}: array {arr.shape} vs sidecar {grid.shape_yx}"
            )
    else:
        # spectral cube: spatial y,x from first two dims
        grid = grid_from_meta(meta, (arr.shape[0], arr.shape[1]))
    return ChannelData(path=path, array=arr, grid=grid, meta=meta, role=role)


def crop_rows(channel: ChannelData, row0: int, row1: int) -> ChannelData:
    """Half-open row crop; updates grid origin/height for the crop (axis-aware)."""
    if channel.array.ndim != 2:
        raise ValueError("crop_rows expects 2-D")
    if row0 < 0 or row1 > channel.array.shape[0] or row1 <= row0:
        raise ValueError(f"invalid row crop [{row0},{row1}) for shape {channel.array.shape}")
    arr = channel.array[row0:row1, :]
    g = channel.grid
    new_h = (row1 - row0) * g.pitch_y_um
    if g.y_increasing_with_row:
        new_origin_y = g.origin_y_um + row0 * g.pitch_y_um
    else:
        # Stage y decreases with row; crop origin is the stage of the new row-0 edge
        new_origin_y = g.origin_y_um + (g.shape_yx[0] - row1) * g.pitch_y_um
    grid = GridSpec(
        shape_yx=arr.shape,
        origin_x_um=g.origin_x_um,
        origin_y_um=new_origin_y,
        width_um=g.width_um,
        height_um=new_h,
        x_increasing_with_col=g.x_increasing_with_col,
        y_increasing_with_row=g.y_increasing_with_row,
    )
    return ChannelData(path=channel.path, array=arr, grid=grid, meta=channel.meta, role=channel.role)


def header_shape(path: Path) -> Tuple[int, ...]:
    """Inspect array shape without full scientific analysis."""
    path = Path(path)
    if path.suffix.lower() in {".tif", ".tiff"}:
        with tifffile.TiffFile(path) as tif:
            page = tif.pages[0]
            return tuple(page.shape)
    if path.suffix.lower() == ".npy":
        # read only header via np.lib.format
        with path.open("rb") as f:
            version = np.lib.format.read_magic(f)
            if version == (1, 0):
                shape, _, _ = np.lib.format.read_array_header_1_0(f)
            else:
                shape, _, _ = np.lib.format.read_array_header_2_0(f)
            return tuple(shape)
    raise ValueError(path)
