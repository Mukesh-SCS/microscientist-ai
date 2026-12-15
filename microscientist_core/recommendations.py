"""Prospective modality recommendations. No held-out AFM/EDS access."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .coordinates import GridSpec, index_to_stage
from .reliability import Reliability


def _stage_center(win: dict, grid: GridSpec) -> Dict[str, float]:
    xs, ys = index_to_stage(
        np.array([float(win["y"])]), np.array([float(win["x"])]), grid
    )
    return {"stage_x_um": float(xs[0]), "stage_y_um": float(ys[0])}


def recommend_for_window(
    *,
    field: str,
    policy: str,
    win: dict,
    grid: GridSpec,
    evidence: Dict[str, float],
    has_bsd: bool,
    reliability_state: str,
) -> Dict[str, Any]:
    """
    Survey-only recommendation. Does not claim modality-selection accuracy.
    """
    stage = _stage_center(win, grid)
    se_c = evidence.get("se_contrast", float("nan"))
    se_g = evidence.get("se_gradient", float("nan"))
    bsd_d = evidence.get("bsd_diffmag", float("nan"))
    bsd_s = evidence.get("bsd_sum", float("nan"))

    channels = ["survey_se"]
    if has_bsd:
        channels.extend(["bsd_NE", "bsd_NW", "bsd_SE", "bsd_SW"])

    # Heuristic abstention / verification / AFM / EDS suggestions
    finite_vals = [v for v in (se_c, se_g, bsd_d, bsd_s) if np.isfinite(v)]
    if not finite_vals or max(finite_vals) < 0.05:
        measurement = "abstention"
        reason = "Survey evidence near floor after robust scaling; insufficient to prioritize a follow-up modality."
        explanation = "Ambiguous: low survey contrast/gradient after normalization."
        state = Reliability.AMBIGUOUS.value
    elif has_bsd and np.isfinite(bsd_d) and bsd_d >= max(se_c if np.isfinite(se_c) else 0, se_g if np.isfinite(se_g) else 0):
        measurement = "AFM"
        reason = "Elevated orientation-invariant BSD detector-difference magnitude relative to SE evidence."
        explanation = "Potential surface-relief or topographic slope contrast (uncalibrated detector proxy)."
        state = reliability_state
    elif np.isfinite(se_c) and se_c >= (se_g if np.isfinite(se_g) else 0):
        measurement = "EDS"
        reason = "Elevated SE intensity contrast; compositional contrast is a hypothesis, not confirmed."
        explanation = "Potential compositional or yield contrast; EDS recommended for investigation only."
        state = reliability_state
    elif np.isfinite(se_g) and se_g > 0.2:
        measurement = "AFM"
        reason = "Elevated SE gradient magnitude without stronger BSD magnitude evidence."
        explanation = "Potential edge/relief structure in secondary-electron channel."
        state = reliability_state
    else:
        measurement = "verification"
        reason = "Survey metadata or channel agreement insufficient to prefer AFM vs EDS."
        explanation = "Ambiguous between compositional and topographic hypotheses."
        state = Reliability.LIMITED.value

    return {
        "region_id": f"{field}:{policy}:r{win['rank']}",
        "field": field,
        "policy": policy,
        "rank": win["rank"],
        "window": {
            "r0": win["r0"],
            "c0": win["c0"],
            "r1": win["r1"],
            "c1": win["c1"],
            "side_px": win["side_px"],
            "center_yx": [win["y"], win["x"]],
        },
        "stage_coordinates_um": stage,
        "available_survey_channels": channels,
        "evidence_values": evidence,
        "potential_scientific_explanation": explanation,
        "recommended_measurement": measurement,
        "reliability_state": state,
        "reason": reason,
        "provenance": "prospective_survey_only_v1",
        "limitations": (
            "Not calibrated modality accuracy; no AFM/EDS seen at recommendation time; "
            "BSD magnitude is not physical slope; placement LIMITED for replay scoring."
        ),
    }


def batch_recommendations(
    *,
    field: str,
    policy: str,
    windows: List[dict],
    grid: GridSpec,
    score_maps: Dict[str, np.ndarray],
    has_bsd: bool,
    reliability_state: str = Reliability.LIMITED.value,
) -> List[Dict[str, Any]]:
    out = []
    for win in windows:
        y, x = win["y"], win["x"]
        evidence = {}
        for key, arr in score_maps.items():
            if arr is not None and 0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]:
                v = arr[y, x]
                evidence[key] = float(v) if np.isfinite(v) else float("nan")
        out.append(
            recommend_for_window(
                field=field,
                policy=policy,
                win=win,
                grid=grid,
                evidence=evidence,
                has_bsd=has_bsd,
                reliability_state=reliability_state,
            )
        )
    return out
