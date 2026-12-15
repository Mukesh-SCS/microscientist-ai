"""Selection geometry edge cases: half-open bounds, odd/even sides, averaging."""
from __future__ import annotations

import numpy as np

from microscientist_core.protocol import window_contained
from microscientist_core.selection import eligible_center_mask, select_topk, window_mean


def test_edge_containment_half_open():
    # side=10, half=5 → center at row 5 gives [0,10); at row 4 gives [-1,9) invalid
    assert window_contained(5, 5, 10, None, (20, 20))
    assert not window_contained(4, 5, 10, None, (20, 20))
    elig = eligible_center_mask((20, 20), 10, None)
    assert elig[5, 5]
    assert not elig[4, 5]


def test_odd_and_even_window_sizes():
    score = np.random.default_rng(0).random((64, 64))
    for side in (10, 11):
        wins = select_topk(score, k=3, side=side, allowed_rows=None)
        for w in wins:
            assert w["r1"] - w["r0"] == side
            assert w["c1"] - w["c0"] == side
            assert window_contained(w["y"], w["x"], side, None, (64, 64))


def test_split_boundary_centers():
    elig = eligible_center_mask((100, 100), 10, (40, 80))
    # r0 >= 40 and r1 <= 80 → cy in [45, 75)
    assert elig[45, 50]
    assert not elig[44, 50]
    assert elig[74, 50]
    assert not elig[75, 50]


def test_exact_window_averaging():
    score = np.zeros((20, 20))
    score[5:15, 5:15] = 2.0
    # center (10,10), side 10 → window [5,15) mean = 2
    assert abs(window_mean(score, 10, 10, 10) - 2.0) < 1e-9
    score[10, 10] = np.nan
    m = window_mean(score, 10, 10, 10)
    assert np.isfinite(m)
    assert abs(m - 2.0) < 1e-6


def test_finite_support_required():
    score = np.full((40, 40), np.nan)
    score[10:30, 10:30] = 1.0
    wins = select_topk(score, k=2, side=10, allowed_rows=None)
    assert len(wins) == 2
    for w in wins:
        assert np.isfinite(w["score"])
