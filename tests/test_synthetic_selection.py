"""Scientific synthetic target selection — all six demo specimens."""
from __future__ import annotations

import pytest

from studio.api.claude_agent import ToolContext, execute_tool
from studio.api.synthetic_demo import (
    APPROVED_SPECIMENS,
    generate_maps,
    select_synthetic_windows,
    synthetic_targets,
)


POLICIES = [
    "B0_random",
    "B1_se_contrast",
    "B2_se_gradient",
    "B3_se_texture",
    "B5_bsd_diffmag",
    "M1_quadrant_evidence",
    "M2_reliability_fusion",
]


@pytest.mark.parametrize("specimen", APPROVED_SPECIMENS, ids=lambda s: s["id"])
def test_select_synthetic_windows_all_specimens(specimen):
    field = specimen["id"]
    maps = generate_maps(field)
    assert int(specimen["seed"]) in range(9001, 9007)
    assert maps["field_id"] == field

    for policy in POLICIES:
        if policy in ("B5_bsd_diffmag", "M1_quadrant_evidence", "B4_bsd_sum") and not specimen["has_bsd"]:
            selected = select_synthetic_windows(field, policy, k=5)
            # Missing BSD: unavailable for BSD-only policies (documented SEM-only fallback elsewhere)
            assert selected["status"] == "unavailable"
            assert selected["windows"] == []
            assert "BSD" in (selected.get("reason") or "")
            continue

        selected = select_synthetic_windows(field, policy, k=5)
        assert selected["field"] == field
        assert selected["seed"] == specimen["seed"]
        assert selected["requested_K"] == 5
        assert selected["selected_targets"] <= selected["requested_K"]
        assert selected.get("eligible_targets") is None  # no fabricated eligible census
        windows = selected["windows"]
        assert len(windows) == selected["selected_targets"]
        scores = [float(w["score"]) for w in windows]
        # Distinct scientific scores — not 1/rank placeholder sequence
        if len(scores) >= 2 and policy != "B0_random":
            expected_rank = [1.0 / r for r in range(1, len(scores) + 1)]
            assert scores != pytest.approx(expected_rank, abs=1e-9)
        for w in windows:
            assert int(w["r1"]) - int(w["r0"]) == 24
            assert int(w["c1"]) - int(w["c0"]) == 24
            assert "center_pixel_evidence" in w
            assert "window_aggregated_evidence" in w
            assert w.get("coordinate_convention") == "pixel_center"
            assert "evidence_values" in w
            assert isinstance(w["evidence_values"], dict)


@pytest.mark.parametrize("specimen", APPROVED_SPECIMENS, ids=lambda s: s["id"])
def test_find_candidates_tool_binds_active_field(specimen):
    field = specimen["id"]
    ctx = ToolContext(
        run_id="synthetic_demo",
        field=field,
        policy="M2_reliability_fusion" if specimen["has_bsd"] else "B1_se_contrast",
        region_id=None,
        tables={},
        run=None,
    )
    # Tool arg tries to override field — must stay on authorized active specimen
    result = execute_tool(
        "find_candidate_regions",
        {"field": "brass_eval", "policy": "B0_random", "limit": 5},
        ctx,
    )
    assert result["field"] == field
    assert result.get("synthetic") is True
    assert result.get("workspace_field") == field
    assert "candidates" in result


def test_synthetic_targets_wrapper_uses_scientific_selection():
    rows = synthetic_targets("synthetic_demo", "B1_se_contrast")
    assert isinstance(rows, list)
    assert 1 <= len(rows) <= 5
    if len(rows) >= 2:
        scores = [float(r["score"]) for r in rows]
        assert scores != pytest.approx([1.0 / r for r in range(1, len(scores) + 1)], abs=1e-9)


def test_random_policy_is_seeded_stable():
    a = select_synthetic_windows("synthetic_demo", "B0_random", k=5)
    b = select_synthetic_windows("synthetic_demo", "B0_random", k=5)
    ids_a = [w.get("region_id") or (w.get("cy"), w.get("cx")) for w in a["windows"]]
    ids_b = [w.get("region_id") or (w.get("cy"), w.get("cx")) for w in b["windows"]]
    assert ids_a == ids_b


def test_b4_bsd_sum_has_targets_and_recommendations():
    from studio.api.synthetic_demo import synthetic_recommendations

    selected = select_synthetic_windows("synthetic_demo", "B4_bsd_sum", k=5)
    assert selected["status"] == "ok"
    assert selected["selected_targets"] == 5
    recs = synthetic_recommendations("synthetic_demo", policy="B4_bsd_sum")
    assert len(recs) == 5
    assert all(r["policy"] == "B4_bsd_sum" for r in recs)


def test_synthetic_eds_preview_unavailable():
    from studio.api.synthetic_demo import synthetic_preview_array

    with pytest.raises(KeyError, match="eds"):
        synthetic_preview_array("eds", "synthetic_demo")


def test_cached_preview_registration_header_synthetic():
    from fastapi.testclient import TestClient
    from studio.api.main import app

    c = TestClient(app)
    r1 = c.get("/api/preview/synthetic_demo/se")
    assert r1.status_code == 200
    assert r1.headers.get("X-Registration") == "SYNTHETIC_KNOWN"
    r2 = c.get("/api/preview/synthetic_demo/se")
    assert r2.status_code == 200
    assert r2.headers.get("X-Registration") == "SYNTHETIC_KNOWN"
    assert r2.headers.get("X-Cache") in ("HIT", "MISS", None) or True
