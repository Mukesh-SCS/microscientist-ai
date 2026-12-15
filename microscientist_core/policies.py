"""Prospective score maps. No AFM/EDS inputs."""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from scipy import ndimage as ndi

from .quadrants import quadrant_maps


def _finite_scale(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    out = np.full(a.shape, np.nan, dtype=float)
    m = mask & np.isfinite(a)
    if m.sum() < 8:
        return out
    v = a[m]
    lo, hi = np.percentile(v, [1, 99])
    denom = max(hi - lo, 1e-12)
    out[m] = np.clip((a[m] - lo) / denom, 0, 1)
    return out


def se_contrast(se: np.ndarray, sigma: float = 2.0) -> np.ndarray:
    se = se.astype(float)
    mask = np.isfinite(se)
    sm = ndi.gaussian_filter(np.nan_to_num(se, nan=np.nanmedian(se[mask]) if mask.any() else 0.0), sigma)
    med = np.median(sm[mask]) if mask.any() else 0.0
    return _finite_scale(np.abs(sm - med), mask)


def se_gradient(se: np.ndarray, sigma: float = 1.0) -> np.ndarray:
    se = se.astype(float)
    mask = np.isfinite(se)
    sm = ndi.gaussian_filter(np.nan_to_num(se, nan=np.nanmedian(se[mask]) if mask.any() else 0.0), sigma)
    gy, gx = np.gradient(sm)
    return _finite_scale(np.hypot(gx, gy), mask)


def se_texture(se: np.ndarray, size: int = 7) -> np.ndarray:
    se = se.astype(float)
    mask = np.isfinite(se)
    fill = np.nanmedian(se[mask]) if mask.any() else 0.0
    x = np.nan_to_num(se, nan=fill)
    mean = ndi.uniform_filter(x, size=size, mode="nearest")
    mean2 = ndi.uniform_filter(x * x, size=size, mode="nearest")
    var = np.maximum(mean2 - mean * mean, 0.0)
    return _finite_scale(var, mask)


def bsd_sum_contrast(ne, nw, se, sw, sigma: float = 2.0) -> np.ndarray:
    q = quadrant_maps(ne, nw, se, sw)
    sm = ndi.gaussian_filter(np.nan_to_num(q["qsum"], nan=0.0), sigma)
    med = np.nanmedian(q["qsum"])
    return _finite_scale(np.abs(sm - med), q["valid"])


def bsd_diff_magnitude(ne, nw, se, sw) -> np.ndarray:
    q = quadrant_maps(ne, nw, se, sw)
    return _finite_scale(q["gmag"], q["valid"])


def reliability_aware_fusion(
    maps: Dict[str, np.ndarray],
    weights: Optional[Dict[str, float]] = None,
) -> np.ndarray:
    """
    Equal-weight mean of available scaled maps after dropping near-constant channels.
    Survey-time only; no AFM/EDS.
    """
    weights = weights or {}
    keys = [k for k, v in maps.items() if v is not None and np.isfinite(v).any()]
    if not keys:
        raise ValueError("no evidence maps")
    shape = maps[keys[0]].shape
    acc = np.zeros(shape, dtype=float)
    wsum = np.zeros(shape, dtype=float)
    for k in keys:
        m = maps[k]
        valid = np.isfinite(m)
        # drop near-constant
        if valid.sum() < 8 or np.nanstd(m) < 1e-8:
            continue
        w = float(weights.get(k, 1.0))
        acc[valid] += w * m[valid]
        wsum[valid] += w
    out = np.full(shape, np.nan)
    ok = wsum > 0
    out[ok] = acc[ok] / wsum[ok]
    return out


def build_policy_maps(
    se: np.ndarray,
    quadrants: Optional[Dict[str, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """Return named score maps for all policies that can be computed."""
    out: Dict[str, np.ndarray] = {
        "B1_se_contrast": se_contrast(se),
        "B2_se_gradient": se_gradient(se),
        "B3_se_texture": se_texture(se),
    }
    if quadrants is not None:
        ne, nw, seq, sw = (
            quadrants["ne"],
            quadrants["nw"],
            quadrants["se"],
            quadrants["sw"],
        )
        out["B4_bsd_sum"] = bsd_sum_contrast(ne, nw, seq, sw)
        out["B5_bsd_diffmag"] = bsd_diff_magnitude(ne, nw, seq, sw)
        # M1 ≡ B5 by design (same Gmag map). Not an independent scientific improvement.
        out["M1_quadrant_evidence"] = out["B5_bsd_diffmag"]
        # M2: equal-weight mean of available scaled maps — NOT calibrated uncertainty / NOT Bayesian IG.
        out["M2_reliability_fusion"] = reliability_aware_fusion(
            {
                "se_contrast": out["B1_se_contrast"],
                "se_gradient": out["B2_se_gradient"],
                "bsd_sum": out["B4_bsd_sum"],
                "bsd_diff": out["B5_bsd_diffmag"],
            }
        )
    else:
        out["M2_reliability_fusion"] = reliability_aware_fusion(
            {
                "se_contrast": out["B1_se_contrast"],
                "se_gradient": out["B2_se_gradient"],
                "se_texture": out["B3_se_texture"],
            }
        )
        # M1 unavailable without quadrants
    return out
