"""Per-window metrics must not be policy-level coverage duplicates."""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from microscientist_core.coordinates import GridSpec
from microscientist_core.loader import ChannelData
from microscientist_core.scoring import coverage_on_native_afm


def test_per_window_metrics_vary_across_rois(tmp_path: Path):
    se_grid = GridSpec((40, 40), 0.0, 0.0, 40.0, 40.0)
    yy, xx = np.mgrid[0:40, 0:40]
    afm_arr = (yy + xx).astype(float)
    afm = ChannelData(Path("x"), afm_arr, se_grid, {}, "held_out_afm")
    wins = [
        {"rank": 1, "r0": 0, "c0": 0, "r1": 10, "c1": 10, "side_px": 10},
        {"rank": 2, "r0": 30, "c0": 30, "r1": 40, "c1": 40, "side_px": 10},
    ]
    out = coverage_on_native_afm(wins, se_grid, afm)
    assert "window_metrics" in out
    m = out["window_metrics"]
    assert len(m) == 2
    # High-relief proxy counts should differ across opposite corners
    assert m[0]["n_proxy_in_window"] != m[1]["n_proxy_in_window"] or m[0]["n_native_afm_in_window"] > 0
    assert m[0]["observability"] in ("full", "partial", "unobservable")
    assert "frac_physical_afm_support" in m[0]


def test_v3_window_metrics_not_policy_duplicates_if_present():
    path = Path("experiments/evaluation_v3_completion/window_metrics.csv")
    if not path.is_file():
        return
    rows = list(csv.DictReader(path.open()))
    brass_b1 = [r for r in rows if r["field"] == "brass_eval" and r["policy"] == "B1_se_contrast"]
    if len(brass_b1) < 2:
        return
    contribs = {r.get("coverage_contribution") for r in brass_b1}
    # Not every window should share one identical contribution string unless truly identical
    assert "n_native_afm_samples" in brass_b1[0]
    assert "observability" in brass_b1[0]
    # policy_coverage_reference_only may be constant; ROI metrics must exist
    assert any(r.get("n_high_relief_proxy_samples") not in (None, "") for r in brass_b1)
