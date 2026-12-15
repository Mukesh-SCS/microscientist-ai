"""Deterministic synthetic microscopy specimen for public demos (not sponsor data)."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np


def _specimen(seed: int = 20261215) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    h, w = 256, 256
    yy, xx = np.mgrid[0:h, 0:w]
    # SE-like survey with three high-contrast features
    se = 0.25 + 0.05 * rng.normal(size=(h, w))
    for cy, cx, amp, rad in ((80, 90, 0.55, 18), (160, 170, 0.7, 22), (120, 60, 0.45, 14)):
        se += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2))
    # Synthetic BSD quadrants → Gmag / sum
    ne = se + 0.08 * (xx / w)
    nw = se + 0.08 * (1 - xx / w)
    se_q = se + 0.08 * (yy / h)
    sw = se + 0.08 * (1 - yy / h)
    qsum = ne + nw + se_q + sw
    gmag = np.hypot((ne + se_q) - (nw + sw), (ne + nw) - (se_q + sw))
    # AFM reference: height correlates with feature centers (known transform: identity)
    afm = 0.1 * rng.normal(size=(h, w))
    for cy, cx, amp, rad in ((80, 90, 1.2, 16), (160, 170, 1.5, 20), (120, 60, 0.9, 12)):
        afm += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2))
    eds = np.clip(se * 0.6 + 0.2 * (xx / w), 0, 1)
    return {
        "se": se.astype(float),
        "gmag": gmag.astype(float),
        "qsum": qsum.astype(float),
        "afm": afm.astype(float),
        "eds": eds.astype(float),
        "texture": (se - ndi_uniform(se, 7)) ** 2,
    }


def ndi_uniform(a: np.ndarray, size: int) -> np.ndarray:
    from scipy import ndimage as ndi

    return ndi.uniform_filter(a, size=size, mode="nearest")


def synthetic_preview_array(channel: str) -> Tuple[np.ndarray, Dict[str, Any]]:
    maps = _specimen()
    if channel not in maps and channel != "bsd":
        raise KeyError(f"synthetic channel {channel} unavailable")
    arr = maps["gmag"] if channel == "bsd" else maps[channel]
    meta = {
        "channel": channel,
        "registration": "SYNTHETIC_KNOWN",
        "pitch_y_um": 0.05,
        "pitch_x_um": 0.05,
        "native_row_offset": 0,
        "displayed_shape_yx": list(arr.shape),
        "native_shape_yx": list(arr.shape),
        "width_um": arr.shape[1] * 0.05,
        "height_um": arr.shape[0] * 0.05,
        "origin_x_um": 0.0,
        "origin_y_um": 0.0,
        "synthetic": True,
        "not_certified_alignment": False,
        "note": "Synthetic demo — not Quantum Design / FusionScope data",
    }
    return arr, meta


def synthetic_targets() -> List[dict]:
    # Three known feature centers as locked demo windows (side 32)
    centers = [(80, 90), (160, 170), (120, 60)]
    side = 32
    half = side // 2
    rows = []
    for policy in ("B1_se_contrast", "M2_reliability_fusion", "B5_bsd_diffmag", "M1_quadrant_evidence"):
        for i, (y, x) in enumerate(centers, start=1):
            r0, c0 = y - half, x - half
            rows.append(
                {
                    "field": "synthetic_demo",
                    "policy": policy,
                    "rank": str(i),
                    "y": str(y),
                    "x": str(x),
                    "r0": str(r0),
                    "c0": str(c0),
                    "r1": str(r0 + side),
                    "c1": str(c0 + side),
                    "r0_local": str(r0),
                    "c0_local": str(c0),
                    "r1_local": str(r0 + side),
                    "c1_local": str(c0 + side),
                    "side_px": str(side),
                    "score": str(1.0 / i),
                    "region_id": f"synthetic_demo:{policy}:r{i}",
                    "synthetic": "true",
                }
            )
    return rows


def synthetic_recommendations() -> List[dict]:
    out = []
    for t in synthetic_targets():
        out.append(
            {
                "region_id": t["region_id"],
                "field": "synthetic_demo",
                "policy": t["policy"],
                "rank": int(t["rank"]),
                "recommended_measurement": "AFM",
                "reliability_state": "SYNTHETIC",
                "reason": "Synthetic high-relief feature center",
                "potential_scientific_explanation": "Demo only — not sponsor-dataset evidence",
                "evidence_values": {"se_contrast": float(t["score"]), "gmag": float(t["score"])},
                "provenance": "synthetic_demo_v1",
                "limitations": "Synthetic specimen; metrics separate from FusionScope results",
                "stage_coordinates_um": {
                    "stage_x_um": float(t["x"]) * 0.05,
                    "stage_y_um": float(t["y"]) * 0.05,
                },
                "window": {
                    "r0": int(t["r0"]),
                    "c0": int(t["c0"]),
                    "r1": int(t["r1"]),
                    "c1": int(t["c1"]),
                    "side_px": int(t["side_px"]),
                    "center_yx": [int(t["y"]), int(t["x"])],
                },
            }
        )
    return out
