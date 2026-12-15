"""Phase 2 selection, scoring, isolation tests."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from microscientist_core.access_control import AccessDenied, assert_allowed_paths, is_forbidden_name
from microscientist_core.policies import build_policy_maps, se_contrast
from microscientist_core.protocol import window_contained, SEED
from microscientist_core.scoring import coverage_on_native_afm, top_decile_mask, afm_gradient_mag
from microscientist_core.selection import eligible_center_mask, prefix_windows, select_topk
from microscientist_core.coordinates import GridSpec
from microscientist_core.loader import ChannelData
from microscientist_core.recommendations import recommend_for_window


def test_half_open_windows_and_containment():
    score = np.random.default_rng(0).normal(size=(100, 100))
    wins = select_topk(score, k=5, side=10, allowed_rows=(20, 80), seed=SEED)
    assert len(wins) <= 5
    for w in wins:
        assert w["r1"] - w["r0"] == 10
        assert w["c1"] - w["c0"] == 10
        assert w["r0"] >= 20 and w["r1"] <= 80
        assert window_contained(w["y"], w["x"], 10, (20, 80), (100, 100))


def test_strict_suppression():
    score = np.ones((200, 200))
    # Peak ridge — still must respect Chebyshev sep
    score[50, 50] = 10
    score[52, 52] = 9
    wins = select_topk(score, k=5, side=10, allowed_rows=None, seed=SEED)
    half = 5
    sep = 5 * half
    for i, a in enumerate(wins):
        for b in wins[i + 1 :]:
            assert max(abs(a["y"] - b["y"]), abs(a["x"] - b["x"])) > sep


def test_deterministic_ranking():
    rng = np.random.default_rng(1)
    score = rng.random((80, 80))
    a = select_topk(score, k=5, side=10, allowed_rows=None, seed=SEED)
    b = select_topk(score, k=5, side=10, allowed_rows=None, seed=SEED)
    assert [(w["y"], w["x"], w["score"]) for w in a] == [(w["y"], w["x"], w["score"]) for w in b]


def test_common_candidate_constraints():
    score = np.random.default_rng(2).random((100, 100))
    elig = eligible_center_mask((100, 100), 20, (10, 90))
    wins_a = select_topk(score, k=3, side=20, allowed_rows=(10, 90))
    wins_b = select_topk(score + 1, k=3, side=20, allowed_rows=(10, 90))  # different scores
    # All centers from both must be in shared eligibility
    for w in wins_a + wins_b:
        assert elig[w["y"], w["x"]]


def test_constant_score_map_and_nan():
    score = np.ones((60, 60))
    wins = select_topk(score, k=3, side=10, allowed_rows=None)
    assert len(wins) == 3
    score2 = np.full((60, 60), np.nan)
    score2[20:40, 20:40] = 1.0
    wins2 = select_topk(score2, k=2, side=10, allowed_rows=None)
    assert all(np.isfinite(w["score"]) for w in wins2)


def test_random_seed_reproducibility():
    a = select_topk(np.zeros((80, 80)), k=5, side=10, allowed_rows=None, seed=123, random_policy=True)
    b = select_topk(np.zeros((80, 80)), k=5, side=10, allowed_rows=None, seed=123, random_policy=True)
    c = select_topk(np.zeros((80, 80)), k=5, side=10, allowed_rows=None, seed=124, random_policy=True)
    assert [(w["y"], w["x"]) for w in a] == [(w["y"], w["x"]) for w in b]
    assert [(w["y"], w["x"]) for w in a] != [(w["y"], w["x"]) for w in c]


def test_budget_shortfall_and_prefix():
    # Tiny eligible region may not fit K=5 with suppression
    score = np.random.default_rng(3).random((40, 40))
    wins = select_topk(score, k=5, side=20, allowed_rows=None)
    assert len(wins) < 5  # suppression + large window
    pref = prefix_windows(wins, 2)
    assert len(pref) == min(2, len(wins))
    if pref:
        assert pref[0]["rank"] == 1


def test_missing_modalities_policy_maps():
    se = np.random.default_rng(4).random((64, 64))
    maps = build_policy_maps(se, quadrants=None)
    assert "B1_se_contrast" in maps
    assert "M2_reliability_fusion" in maps
    assert "B4_bsd_sum" not in maps
    assert "M1_quadrant_evidence" not in maps


def test_forbidden_reference_access(tmp_path: Path):
    root = tmp_path / "survey"
    root.mkdir()
    se = root / "sem_se_test.tif"
    se.write_bytes(b"not-a-real-tif")
    afm = root / "afm_height.tif"
    afm.write_bytes(b"x")
    assert is_forbidden_name(afm)
    with pytest.raises(AccessDenied):
        assert_allowed_paths([afm], [root])
    # symlink to AFM via allowed-looking name
    link = root / "sem_se_alias.tif"
    link.symlink_to(afm)
    with pytest.raises(AccessDenied):
        assert_allowed_paths([link], [root])


def test_empty_proxy_returns_na():
    grid = GridSpec((10, 10), 0.0, 0.0, 10.0, 10.0)
    afm_grid = GridSpec((10, 10), 100.0, 100.0, 10.0, 10.0)  # no overlap
    afm = ChannelData(Path("x"), np.ones((10, 10)), afm_grid, {}, "held_out_afm")
    se_grid = grid
    wins = [{"r0": 0, "c0": 0, "r1": 5, "c1": 5, "side_px": 5}]
    out = coverage_on_native_afm(wins, se_grid, afm)
    assert out["status"] == "NA"
    assert out["reason"] == "empty_proxy"
    assert out["coverage"] != out["coverage"]  # NaN


def test_native_grid_top_decile():
    g = np.arange(100.0).reshape(10, 10)
    m = np.ones((10, 10), dtype=bool)
    proxy = top_decile_mask(g, m)
    assert proxy.sum() == 10  # top 10% of 100


def test_partial_overlap_flagged():
    se_grid = GridSpec((50, 50), 0.0, 0.0, 50.0, 50.0)
    afm_arr = np.random.default_rng(5).normal(size=(20, 20))
    afm_grid = GridSpec((20, 20), 0.0, 0.0, 20.0, 20.0)  # partial field overlap
    afm = ChannelData(Path("x"), afm_arr, afm_grid, {}, "held_out_afm")
    # Window entirely in SE but mostly outside AFM
    wins = [{"r0": 40, "c0": 40, "r1": 50, "c1": 50, "side_px": 10}]
    out = coverage_on_native_afm(wins, se_grid, afm)
    assert out["n_zero_overlap_windows"] >= 1 or out["status"] == "NA"


def test_recommendation_provenance():
    grid = GridSpec((100, 100), 0.0, 0.0, 100.0, 100.0)
    win = {"rank": 1, "y": 50, "x": 50, "r0": 25, "c0": 25, "r1": 75, "c1": 75, "side_px": 50}
    rec = recommend_for_window(
        field="brass_eval",
        policy="M2_reliability_fusion",
        win=win,
        grid=grid,
        evidence={"se_contrast": 0.8, "se_gradient": 0.2},
        has_bsd=True,
        reliability_state="LIMITED",
    )
    assert rec["provenance"] == "prospective_survey_only_v1"
    assert "limitations" in rec
    assert rec["recommended_measurement"] in {"AFM", "EDS", "verification", "abstention"}


def test_evaluation_refusal_without_hash(tmp_path: Path):
    from microscientist_core.evaluate import verify_target_hashes

    d = tmp_path / "prospective"
    d.mkdir()
    (d / "targets.csv").write_text("field,policy\n")
    (d / "input_manifest.json").write_text("{}\n")
    (d / "recommendations.json").write_text("[]\n")
    (d / "random_seed_schedule.json").write_text("{}\n")
    (d / "target_hashes.json").write_text(json.dumps({"targets.csv": "deadbeef"}) + "\n")
    assert verify_target_hashes(d) is False


def test_eval_row_stage_band_uses_y_not_x():
    from microscientist_core.scoring import eval_row_stage_band

    # Deliberately different x/y origins so an (x,y) unpack swap is obvious
    grid = GridSpec((100, 100), origin_x_um=500.0, origin_y_um=-200.0, width_um=10.0, height_um=20.0)
    lo, hi = eval_row_stage_band(grid, 40, 100)
    # Rows 40..99 should lie near y = -200 + (40.5..99.5)*0.2
    assert lo < -100 and hi < -100  # still near -200 origin, not near +500
    assert hi > lo
    assert abs(lo - (-200.0 + 40 * 0.2)) < 1.0
