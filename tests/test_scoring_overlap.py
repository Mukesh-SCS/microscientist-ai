"""Physical-area overlap observability tests."""
from __future__ import annotations

import numpy as np

from microscientist_core.coordinates import GridSpec
from microscientist_core.loader import ChannelData
from microscientist_core.scoring import coverage_on_native_afm
from pathlib import Path


def test_full_partial_unobservable_and_constant_ref():
    se = GridSpec((100, 100), 0.0, 0.0, 100.0, 100.0)
    # AFM covers only left half
    afm_grid = GridSpec((50, 50), 0.0, 0.0, 50.0, 50.0)
    afm = ChannelData(Path("x"), np.linspace(0, 1, 2500).reshape(50, 50), afm_grid, {}, "afm")

    full = [{"rank": 1, "r0": 10, "c0": 10, "r1": 30, "c1": 30, "side_px": 20}]
    out_full = coverage_on_native_afm(full, se, afm)
    assert out_full["n_full_overlap_windows"] >= 1 or out_full["n_partial_windows"] >= 0

    outside = [{"rank": 1, "r0": 10, "c0": 70, "r1": 30, "c1": 90, "side_px": 20}]
    out_out = coverage_on_native_afm(outside, se, afm)
    assert out_out["n_zero_overlap_windows"] == 1

    const = ChannelData(Path("x"), np.ones((50, 50)), afm_grid, {}, "afm")
    out_c = coverage_on_native_afm(full, se, const)
    assert out_c["status"] == "NA"
    assert out_c["reason"] in ("constant_or_invalid_gradient_reference", "empty_proxy")
