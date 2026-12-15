"""Four-quadrant BSD evidence. Formulas are provisional detector proxies."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np


ORIENTATION_CANDIDATES = (
    {"name": "identity", "swap_xy": False, "flip_x": False, "flip_y": False},
    {"name": "flip_x", "swap_xy": False, "flip_x": True, "flip_y": False},
    {"name": "flip_y", "swap_xy": False, "flip_x": False, "flip_y": True},
    {"name": "flip_xy", "swap_xy": False, "flip_x": True, "flip_y": True},
    {"name": "swap", "swap_xy": True, "flip_x": False, "flip_y": False},
    {"name": "swap_flip_x", "swap_xy": True, "flip_x": True, "flip_y": False},
    {"name": "swap_flip_y", "swap_xy": True, "flip_x": False, "flip_y": True},
    {"name": "swap_flip_xy", "swap_xy": True, "flip_x": True, "flip_y": True},
)


def quadrant_maps(
    ne: np.ndarray,
    nw: np.ndarray,
    se: np.ndarray,
    sw: np.ndarray,
    eps: float = 1e-12,
) -> Dict[str, np.ndarray]:
    for a in (ne, nw, se, sw):
        if a.shape != ne.shape or a.ndim != 2:
            raise ValueError("quadrants must be matching 2-D arrays")
    ne = ne.astype(float)
    nw = nw.astype(float)
    se = se.astype(float)
    sw = sw.astype(float)
    qsum = ne + nw + se + sw
    valid = np.isfinite(ne) & np.isfinite(nw) & np.isfinite(se) & np.isfinite(sw)
    valid &= qsum > eps
    gx = np.full(ne.shape, np.nan)
    gy = np.full(ne.shape, np.nan)
    gx[valid] = ((ne[valid] + se[valid]) - (nw[valid] + sw[valid])) / qsum[valid]
    gy[valid] = ((ne[valid] + nw[valid]) - (se[valid] + sw[valid])) / qsum[valid]
    gmag = np.hypot(gx, gy)
    contrast = np.full(ne.shape, np.nan)
    med = np.nanmedian(qsum)
    contrast[valid] = np.abs(qsum[valid] - med)
    return {
        "qsum": qsum,
        "gx": gx,
        "gy": gy,
        "gmag": gmag,
        "sum_contrast": contrast,
        "valid": valid,
    }


def apply_orientation(
    gx: np.ndarray, gy: np.ndarray, cand: dict
) -> Tuple[np.ndarray, np.ndarray]:
    x, y = gx, gy
    if cand["flip_x"]:
        x = -x
    if cand["flip_y"]:
        y = -y
    if cand["swap_xy"]:
        x, y = y, x
    return x, y


def signed_correlation(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 32:
        return float("nan")
    aa = a[m] - a[m].mean()
    bb = b[m] - b[m].mean()
    denom = np.sqrt((aa * aa).sum() * (bb * bb).sum())
    if denom <= 0:
        return float("nan")
    return float((aa * bb).sum() / denom)


def score_orientations(
    gx: np.ndarray,
    gy: np.ndarray,
    afm_gx: np.ndarray,
    afm_gy: np.ndarray,
    mask: np.ndarray,
) -> list[dict]:
    rows = []
    for cand in ORIENTATION_CANDIDATES:
        px, py = apply_orientation(gx, gy, cand)
        cx = signed_correlation(px, afm_gx, mask)
        cy = signed_correlation(py, afm_gy, mask)
        rows.append(
            {
                "name": cand["name"],
                "corr_x": cx,
                "corr_y": cy,
                "score": (
                    (0.0 if not np.isfinite(cx) else cx)
                    + (0.0 if not np.isfinite(cy) else cy)
                )
                / 2.0,
            }
        )
    rows.sort(key=lambda r: (-(r["score"] if np.isfinite(r["score"]) else -1), r["name"]))
    return rows
