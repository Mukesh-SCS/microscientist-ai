"""Public loader/coordinate tests use synthetic fixtures only."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import tifffile

from microscientist_core.loader import crop_rows, load_channel, read_array
from microscientist_core.coordinates import GridSpec, index_to_stage
from microscientist_core.metadata import grid_from_meta


@pytest.fixture
def synth_tif(tmp_path: Path):
    arr = np.arange(20 * 30, dtype=np.float32).reshape(20, 30)
    path = tmp_path / "survey_se.tif"
    tifffile.imwrite(path, arr)
    meta = {
        "shape_yx": [20, 30],
        "scan_width_um": 30.0,
        "scan_height_um": 20.0,
        "region_origin_x_um": 100.0,
        "region_origin_y_um": -50.0,
        "x_increasing_with_col": True,
        "y_increasing_with_row": True,
    }
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path


def test_load_and_crop_updates_origin(synth_tif: Path):
    ch = load_channel(synth_tif, "survey_se")
    assert ch.array.shape == (20, 30)
    crop = crop_rows(ch, 5, 15)
    assert crop.array.shape == (10, 30)
    assert abs(crop.grid.origin_y_um - (-50.0 + 5 * ch.grid.pitch_y_um)) < 1e-9


def test_crop_reversed_y_axis(tmp_path: Path):
    arr = np.zeros((10, 8), dtype=np.float32)
    path = tmp_path / "rev.tif"
    tifffile.imwrite(path, arr)
    meta = {
        "shape_yx": [10, 8],
        "scan_width_um": 8.0,
        "scan_height_um": 10.0,
        "region_origin_x_um": 0.0,
        "region_origin_y_um": 0.0,
        "y_increasing_with_row": False,
        "x_increasing_with_col": True,
    }
    path.with_suffix(".json").write_text(json.dumps(meta))
    ch = load_channel(path)
    crop = crop_rows(ch, 2, 8)
    # new_origin = 0 + (10-8)*1.0 = 2.0
    assert abs(crop.grid.origin_y_um - 2.0) < 1e-9


def test_reject_nonspectral_3d(tmp_path: Path):
    path = tmp_path / "stack.tif"
    tifffile.imwrite(path, np.zeros((4, 8, 8), dtype=np.float32))
    with pytest.raises(ValueError, match="spectral"):
        read_array(path)


def test_nonfinite_geometry_rejected():
    with pytest.raises(ValueError, match="nonfinite"):
        grid_from_meta(
            {
                "shape_yx": [10, 10],
                "scan_width_um": float("nan"),
                "scan_height_um": 10.0,
                "region_origin_x_um": 0.0,
                "region_origin_y_um": 0.0,
            }
        )


def test_shape_mismatch_raises(tmp_path: Path):
    path = tmp_path / "bad.tif"
    tifffile.imwrite(path, np.zeros((5, 5), dtype=np.float32))
    path.with_suffix(".json").write_text(
        json.dumps(
            {
                "shape_yx": [9, 9],
                "scan_width_um": 9.0,
                "scan_height_um": 9.0,
                "region_origin_x_um": 0.0,
                "region_origin_y_um": 0.0,
            }
        )
    )
    with pytest.raises(ValueError, match="Shape mismatch"):
        load_channel(path)
