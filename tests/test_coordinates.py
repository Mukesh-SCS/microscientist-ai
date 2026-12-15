import numpy as np
import pytest

from microscientist_core.coordinates import (
    GridSpec,
    Similarity2D,
    index_to_stage,
    overlap_rectangle,
    resample_moving_to_reference,
    round_trip_error_um,
    sample_bilinear,
    stage_to_index,
)


def test_round_trip_equal_pitch():
    g = GridSpec((100, 80), 0.0, 0.0, 10.0, 12.5)
    assert round_trip_error_um(g) < 1e-9


def test_unequal_pitch_and_nonsquare():
    g = GridSpec((50, 100), -10.0, 5.0, 70.0, 20.0)  # 0.7 um/px x, 0.4 um/px y
    assert abs(g.pitch_x_um - 0.7) < 1e-12
    assert abs(g.pitch_y_um - 0.4) < 1e-12
    assert round_trip_error_um(g) < 1e-9


def test_axis_inversion():
    g = GridSpec((40, 40), 0.0, 0.0, 4.0, 4.0, x_increasing_with_col=False, y_increasing_with_row=False)
    x, y = index_to_stage(np.array([0.0]), np.array([0.0]), g)
    assert x[0] > g.origin_x_um
    r, c = stage_to_index(x, y, g)
    assert abs(r[0]) < 1e-9 and abs(c[0]) < 1e-9


def test_subpixel_and_nan():
    img = np.arange(25, dtype=float).reshape(5, 5)
    img[2, 2] = np.nan
    val = sample_bilinear(img, np.array([0.25]), np.array([0.25]))
    assert np.isfinite(val[0])
    val2 = sample_bilinear(img, np.array([2.0]), np.array([2.0]))
    assert not np.isfinite(val2[0])  # center is NaN


def test_partial_and_no_overlap():
    a = GridSpec((10, 10), 0.0, 0.0, 10.0, 10.0)
    b = GridSpec((10, 10), 5.0, 5.0, 10.0, 10.0)
    c = GridSpec((10, 10), 100.0, 100.0, 1.0, 1.0)
    ov = overlap_rectangle(a, b)
    assert ov is not None and ov[1] - ov[0] == 5.0
    assert overlap_rectangle(a, c) is None


def test_resample_unequal_resolution():
    moving = np.zeros((20, 20))
    moving[10, 10] = 1.0
    mg = GridSpec((20, 20), 0.0, 0.0, 20.0, 20.0)
    rg = GridSpec((40, 40), 0.0, 0.0, 20.0, 20.0)
    sampled, valid = resample_moving_to_reference(moving, mg, rg, None)
    assert sampled.shape == (40, 40)
    assert valid.any()
