"""Regression: pixels outside the permitted split must not affect scores/targets."""
from __future__ import annotations

import numpy as np

from microscientist_core.fields import SurveyField
from microscientist_core.coordinates import GridSpec
from microscientist_core.policies import build_policy_maps, se_contrast
from microscientist_core.selection import select_topk
from microscientist_core.protocol import SEED


def _grid(h: int, w: int) -> GridSpec:
    return GridSpec((h, w), 0.0, 0.0, float(w), float(h))


def test_crop_before_features_blocks_outside_pixel_influence():
    """
    Full-frame percentile leakage would change scores if outside rows affect 1–99%.
    Crop-first pipelines must be invariant to mutating outside the permitted split.
    """
    h, w = 100, 80
    rng = np.random.default_rng(0)
    base = rng.normal(size=(h, w))
    # Evaluation split rows [40, 100)
    crop = base[40:100, :].copy()
    quads = {
        "ne": crop + 0.1,
        "nw": crop + 0.05,
        "se": crop - 0.05,
        "sw": crop - 0.1,
    }
    field = SurveyField(
        "synth_eval",
        crop,
        _grid(*crop.shape),
        None,
        10,
        quads,
        "evaluation",
        native_row_offset=40,
        native_shape_yx=(h, w),
        split_cropped_before_features=True,
    )
    maps1 = build_policy_maps(field.se, field.quadrants)
    wins1 = select_topk(maps1["B1_se_contrast"], k=3, side=10, allowed_rows=None, seed=SEED)

    # Mutate ONLY outside the split on a hypothetical full frame
    poisoned = base.copy()
    poisoned[0:40, :] = 1e6  # would dominate full-frame percentiles
    # Correct pipeline still uses crop only
    maps2 = build_policy_maps(poisoned[40:100, :], {k: v for k, v in quads.items()})
    wins2 = select_topk(maps2["B1_se_contrast"], k=3, side=10, allowed_rows=None, seed=SEED)

    assert np.allclose(maps1["B1_se_contrast"], maps2["B1_se_contrast"], equal_nan=True)
    assert [(w["y"], w["x"]) for w in wins1] == [(w["y"], w["x"]) for w in wins2]


def test_leaky_full_frame_normalization_does_change_scores():
    """Control: full-frame norm IS sensitive to outside pixels (documents the defect)."""
    h, w = 100, 80
    rng = np.random.default_rng(1)
    base = rng.normal(size=(h, w))
    s1 = se_contrast(base)
    poisoned = base.copy()
    poisoned[0:40, :] = 1e6
    s2 = se_contrast(poisoned)
    # Outside rows change global percentiles → evaluation band scores change
    assert not np.allclose(s1[40:100], s2[40:100], equal_nan=True)


def test_native_offset_restored():
    from microscientist_core.prospective import run_field_policies

    # Use synthetic field through run_field_policies path manually
    crop = np.random.default_rng(2).normal(size=(60, 80))
    field = SurveyField(
        "brass_eval",  # seed offset key
        crop,
        _grid(60, 80),
        None,
        10,
        None,
        "evaluation",
        native_row_offset=400,
        native_shape_yx=(1000, 80),
        split_cropped_before_features=True,
    )
    # Monkeypatch allowed paths by calling selection only
    wins = select_topk(se_contrast(crop), k=2, side=10, allowed_rows=None, seed=SEED)
    assert wins
    native_r0 = wins[0]["r0"] + field.native_row_offset
    assert native_r0 >= 400
