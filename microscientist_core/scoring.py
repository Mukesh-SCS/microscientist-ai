"""Independent AFM scoring after target lock. Uses native AFM grid samples."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

from .coordinates import GridSpec, index_to_stage, stage_to_index
from .loader import ChannelData
from .registration import gradient_pair


def afm_gradient_mag(afm: np.ndarray, pitch_y_um: float, pitch_x_um: float, sigma: float = 1.0) -> np.ndarray:
    """Gradient magnitude with physical spacing (per micrometre)."""
    fill = np.nanmedian(afm[np.isfinite(afm)]) if np.isfinite(afm).any() else 0.0
    sm = ndi.gaussian_filter(np.nan_to_num(afm, nan=fill), sigma)
    gy, gx = np.gradient(sm, pitch_y_um, pitch_x_um)
    return np.hypot(gx, gy)


def top_decile_mask(gmag: np.ndarray, valid: np.ndarray) -> np.ndarray:
    m = valid & np.isfinite(gmag)
    if m.sum() < 16:
        return np.zeros_like(gmag, dtype=bool)
    thr = np.percentile(gmag[m], 90)
    return m & (gmag >= thr)


def window_covers_stage(
    r0: int, c0: int, r1: int, c1: int, se_grid: GridSpec
) -> Tuple[float, float, float, float]:
    """Stage AABB of half-open window in micrometres (x0,x1,y0,y1)."""
    # pixel-center corners approx using edges of half-open window
    # Use centers of included pixels: rows r0..r1-1, cols c0..c1-1
    rows = np.array([r0, r1 - 1], dtype=float)
    cols = np.array([c0, c1 - 1], dtype=float)
    xs, ys = [], []
    for r in rows:
        for c in cols:
            x, y = index_to_stage(np.array([r]), np.array([c]), se_grid)
            xs.append(float(x[0]))
            ys.append(float(y[0]))
    # expand by half pitch to approximate pixel footprint
    x0, x1 = min(xs) - 0.5 * se_grid.pitch_x_um, max(xs) + 0.5 * se_grid.pitch_x_um
    y0, y1 = min(ys) - 0.5 * se_grid.pitch_y_um, max(ys) + 0.5 * se_grid.pitch_y_um
    return x0, x1, y0, y1


def coverage_on_native_afm(
    windows: List[dict],
    se_grid: GridSpec,
    afm: ChannelData,
    *,
    eval_row_stage: Optional[Tuple[float, float]] = None,
    precomputed: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """
    Primary metric: fraction of top-decile AFM gradient proxy covered.

    Denominator: native AFM pixels whose stage centers lie in valid evaluation
    overlap with the SE survey field (and optional y-stage constraint).
    """
    if precomputed is None:
        gmag = afm_gradient_mag(afm.array, afm.grid.pitch_y_um, afm.grid.pitch_x_um)
        yy, xx = np.indices(afm.array.shape)
        xs, ys = index_to_stage(yy.astype(float), xx.astype(float), afm.grid)
        sx0, sx1, sy0, sy1 = se_grid.stage_extent()
        in_se = (xs >= sx0) & (xs <= sx1) & (ys >= sy0) & (ys <= sy1) & np.isfinite(afm.array)
        if eval_row_stage is not None:
            y_lo, y_hi = eval_row_stage
            in_se &= (ys >= min(y_lo, y_hi)) & (ys <= max(y_lo, y_hi))
        proxy = top_decile_mask(gmag, in_se)
        precomputed = {"gmag": gmag, "xs": xs, "ys": ys, "in_se": in_se, "proxy": proxy}
    xs = precomputed["xs"]
    ys = precomputed["ys"]
    in_se = precomputed["in_se"]
    proxy = precomputed["proxy"]
    n_proxy = int(proxy.sum())
    if n_proxy == 0:
        return {
            "status": "NA",
            "reason": "empty_proxy",
            "n_proxy": 0,
            "n_covered": 0,
            "coverage": float("nan"),
            "n_ref_overlap": int(in_se.sum()),
            "n_zero_overlap_windows": 0,
            "n_partial_windows": 0,
        }

    # Constant / invalid gradient reference → empty proxy already handled; also refuse if all equal
    gmag = precomputed["gmag"]
    if np.nanstd(gmag[in_se]) < 1e-15:
        return {
            "status": "NA",
            "reason": "constant_or_invalid_gradient_reference",
            "n_proxy": 0,
            "n_covered": 0,
            "coverage": float("nan"),
            "n_ref_overlap": int(in_se.sum()),
            "n_zero_overlap_windows": 0,
            "n_partial_windows": 0,
        }

    covered = np.zeros_like(proxy, dtype=bool)
    zero = 0
    partial = 0
    full = 0
    per_window = []
    afm_pixel_area = float(afm.grid.pitch_x_um * afm.grid.pitch_y_um)
    for win in windows:
        x0, x1, y0, y1 = window_covers_stage(win["r0"], win["c0"], win["r1"], win["c1"], se_grid)
        win_area = abs(x1 - x0) * abs(y1 - y0)
        inside = (xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1) & in_se
        n_in = int(inside.sum())
        observed_area = n_in * afm_pixel_area
        # Physical observability: fraction of requested window stage area with AFM samples
        frac_obs = float(observed_area / win_area) if win_area > 0 else 0.0
        if n_in == 0 or frac_obs <= 0:
            zero += 1
            obs = "unobservable"
        elif frac_obs < 0.95:
            partial += 1
            obs = "partial"
        else:
            full += 1
            obs = "full"
        n_proxy_win = int((inside & proxy).sum())
        per_window.append(
            {
                "rank": win.get("rank"),
                "observability": obs,
                "frac_physical_afm_support": frac_obs,
                "n_native_afm_in_window": n_in,
                "n_proxy_in_window": n_proxy_win,
                "requested_area_um2": win_area,
            }
        )
        covered |= inside & proxy

    n_cov = int(covered.sum())
    return {
        "status": "OK_NOMINAL_PLACEMENT",
        "placement_label": "conditional_nominal_stage_replay",
        "n_proxy": n_proxy,
        "n_covered": n_cov,
        "coverage": float(n_cov / n_proxy),
        "n_ref_overlap": int(in_se.sum()),
        "n_zero_overlap_windows": zero,
        "n_partial_windows": partial,
        "n_full_overlap_windows": full,
        "requested_windows": len(windows),
        "realized_windows": len(windows),
        "window_metrics": per_window,
        "_precomputed": precomputed,
    }


def prepare_afm_coverage_context(
    se_grid: GridSpec,
    afm: ChannelData,
    eval_row_stage: Optional[Tuple[float, float]] = None,
) -> Dict[str, object]:
    gmag = afm_gradient_mag(afm.array, afm.grid.pitch_y_um, afm.grid.pitch_x_um)
    yy, xx = np.indices(afm.array.shape)
    xs, ys = index_to_stage(yy.astype(float), xx.astype(float), afm.grid)
    sx0, sx1, sy0, sy1 = se_grid.stage_extent()
    in_se = (xs >= sx0) & (xs <= sx1) & (ys >= sy0) & (ys <= sy1) & np.isfinite(afm.array)
    if eval_row_stage is not None:
        y_lo, y_hi = eval_row_stage
        in_se &= (ys >= min(y_lo, y_hi)) & (ys <= max(y_lo, y_hi))
    proxy = top_decile_mask(gmag, in_se)
    return {"gmag": gmag, "xs": xs, "ys": ys, "in_se": in_se, "proxy": proxy}


def eval_row_stage_band(se_grid: GridSpec, row0: int, row1: int) -> Tuple[float, float]:
    """Stage y band covering half-open SEM rows [row0, row1)."""
    # index_to_stage returns (x, y); unpack accordingly.
    _, y0 = index_to_stage(np.array([row0 + 0.0]), np.array([0.0]), se_grid)
    _, y1 = index_to_stage(np.array([row1 - 1.0]), np.array([0.0]), se_grid)
    # expand by half pitch
    lo = float(min(y0[0], y1[0]) - 0.5 * se_grid.pitch_y_um)
    hi = float(max(y0[0], y1[0]) + 0.5 * se_grid.pitch_y_um)
    return lo, hi
