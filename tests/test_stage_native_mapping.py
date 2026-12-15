"""Regression tests for survey→stage→native-AFM mapping (no index normalization)."""
from __future__ import annotations

import numpy as np
import pytest

from microscientist_core.coordinates import (
    GridSpec,
    map_survey_pick_to_native_afm,
    stage_aabb_on_native_afm,
    survey_window_stage_aabb,
)


def test_different_origins_partial_overlap():
    survey = GridSpec((100, 100), 0.0, 0.0, 10.0, 10.0)
    afm = GridSpec((50, 50), 5.0, 5.0, 5.0, 5.0)  # nested in corner
    mapped = map_survey_pick_to_native_afm(
        cy=25, cx=25, side_px=20, survey_grid=survey, afm_grid=afm, min_support_frac=0.1
    )
    # Window around (2.5,2.5)µm has no overlap with AFM starting at 5µm
    assert mapped["observable"] is False
    assert mapped["r0"] is None

    mapped2 = map_survey_pick_to_native_afm(
        cy=75, cx=75, side_px=20, survey_grid=survey, afm_grid=afm, min_support_frac=0.1
    )
    assert mapped2["observable"] is True
    assert mapped2["r0"] is not None


def test_nested_fov_and_resolution():
    survey = GridSpec((200, 200), 0.0, 0.0, 20.0, 20.0)  # 0.1 µm/px
    afm = GridSpec((100, 100), 5.0, 5.0, 10.0, 10.0)  # 0.1 µm/px nested
    mapped = map_survey_pick_to_native_afm(
        cy=100, cx=100, side_px=40, survey_grid=survey, afm_grid=afm, physical_side_um=4.0
    )
    assert mapped["observable"] is True
    assert mapped["r1"] - mapped["r0"] == pytest.approx(40, abs=1)


def test_reversed_axes_and_nonsquare_pixels():
    survey = GridSpec(
        (80, 100),
        0.0,
        0.0,
        50.0,
        20.0,
        x_increasing_with_col=False,
        y_increasing_with_row=False,
    )
    afm = GridSpec(
        (40, 50),
        0.0,
        0.0,
        50.0,
        20.0,
        x_increasing_with_col=False,
        y_increasing_with_row=False,
    )
    x0, x1, y0, y1 = survey_window_stage_aabb(10, 10, 30, 30, survey)
    out = stage_aabb_on_native_afm(x0, x1, y0, y1, afm, min_support_frac=0.2)
    assert out["observable"] is True
    assert out["r0"] is not None


def test_unobservable_not_clamped_into_validity():
    survey = GridSpec((64, 64), 0.0, 0.0, 6.4, 6.4)
    afm = GridSpec((32, 32), 100.0, 100.0, 3.2, 3.2)  # disjoint
    mapped = map_survey_pick_to_native_afm(
        cy=32, cx=32, side_px=16, survey_grid=survey, afm_grid=afm, physical_side_um=1.6
    )
    assert mapped["observable"] is False
    assert mapped["r0"] is None
    assert mapped["reason"] in ("no_stage_overlap", "outside_afm_index_bounds", "matched_physical_window_outside_afm")


def test_matched_physical_window_outside_is_unobservable():
    survey = GridSpec((100, 100), 0.0, 0.0, 10.0, 10.0)
    afm = GridSpec((20, 20), 4.5, 4.5, 1.0, 1.0)  # tiny nested FOV
    # Request a physical window larger than AFM extent → must not clamp
    mapped = map_survey_pick_to_native_afm(
        cy=50,
        cx=50,
        side_px=10,
        survey_grid=survey,
        afm_grid=afm,
        physical_side_um=5.0,
        min_support_frac=0.01,
    )
    assert mapped["observable"] is False
    assert mapped["reason"] == "matched_physical_window_outside_afm"
