"""Development-only registration utilities."""
from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
from scipy import ndimage as ndi

from .coordinates import GridSpec, Similarity2D, overlap_rectangle, resample_moving_to_reference


def gradient_pair(z: np.ndarray, sigma: float = 1.0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    sm = ndi.gaussian_filter(np.nan_to_num(z, nan=np.nanmedian(z[np.isfinite(z)]) if np.isfinite(z).any() else 0.0), sigma)
    gy, gx = np.gradient(sm)
    return gx, gy, np.hypot(gx, gy)


def masked_pearson(a: np.ndarray, b: np.ndarray, mask: np.ndarray) -> float:
    m = mask & np.isfinite(a) & np.isfinite(b)
    if m.sum() < 32:
        return float("nan")
    aa = a[m]
    bb = b[m]
    aa = aa - aa.mean()
    bb = bb - bb.mean()
    denom = np.sqrt((aa * aa).sum() * (bb * bb).sum())
    if denom <= 0:
        return float("nan")
    return float((aa * bb).sum() / denom)


def nominal_stage_placement(
    moving: np.ndarray,
    moving_grid: GridSpec,
    reference_grid: GridSpec,
) -> Dict[str, object]:
    sampled, valid = resample_moving_to_reference(moving, moving_grid, reference_grid, None)
    return {
        "method": "nominal_stage",
        "transform": Similarity2D(),
        "sampled": sampled,
        "valid": valid,
        "overlap_um": overlap_rectangle(moving_grid, reference_grid),
        "n_valid": int(valid.sum()),
    }


def translation_search(
    moving: np.ndarray,
    moving_grid: GridSpec,
    reference: np.ndarray,
    reference_grid: GridSpec,
    ref_feature: np.ndarray,
    mov_feature: np.ndarray | None = None,
    shift_um: float = 1.5,
    step_um: float = 0.25,
    mask: np.ndarray | None = None,
) -> Dict[str, object]:
    """
    Search translations of moving stage relative to reference stage.
    Features must be on the reference grid after nominal resampling of moving.
    """
    if mov_feature is None:
        base = nominal_stage_placement(moving, moving_grid, reference_grid)
        mov_on_ref = base["sampled"]
        base_valid = base["valid"]
    else:
        mov_on_ref = mov_feature
        base_valid = np.isfinite(mov_on_ref)
    if mask is None:
        mask = np.ones(reference_grid.shape_yx, dtype=bool)
    best = None
    shifts = np.arange(-shift_um, shift_um + 1e-12, step_um)
    for dy in shifts:
        for dx in shifts:
            # shift moving feature on reference grid by physical amount
            sy = int(round(dy / reference_grid.pitch_y_um))
            sx = int(round(dx / reference_grid.pitch_x_um))
            shifted = ndi.shift(np.nan_to_num(mov_on_ref, nan=0.0), (sy, sx), order=1, cval=0.0)
            valid = base_valid.copy()
            if sy > 0:
                valid[:sy, :] = False
            elif sy < 0:
                valid[sy:, :] = False
            if sx > 0:
                valid[:, :sx] = False
            elif sx < 0:
                valid[:, sx:] = False
            valid &= mask & np.isfinite(ref_feature)
            corr = masked_pearson(shifted, ref_feature, valid)
            score = corr if np.isfinite(corr) else -np.inf
            if best is None or score > best["corr"]:
                best = {
                    "method": "translation_search",
                    "dx_um": float(dx),
                    "dy_um": float(dy),
                    "corr": float(corr) if np.isfinite(corr) else float("nan"),
                    "n_valid": int(valid.sum()),
                    "transform": Similarity2D(translation_x_um=dx, translation_y_um=dy),
                }
    return best or {
        "method": "translation_search",
        "corr": float("nan"),
        "n_valid": 0,
        "transform": Similarity2D(),
    }


def sensitivity_curve(
    moving_feat: np.ndarray,
    ref_feat: np.ndarray,
    mask: np.ndarray,
    pitch_y_um: float,
    pitch_x_um: float,
    shifts_um: tuple[float, ...] = (-1.0, -0.5, 0.0, 0.5, 1.0),
) -> list[dict]:
    rows = []
    for dy in shifts_um:
        for dx in shifts_um:
            sy = int(round(dy / pitch_y_um))
            sx = int(round(dx / pitch_x_um))
            shifted = ndi.shift(np.nan_to_num(moving_feat, nan=0.0), (sy, sx), order=1, cval=0.0)
            valid = mask.copy()
            if sy > 0:
                valid[:sy, :] = False
            elif sy < 0:
                valid[sy:, :] = False
            if sx > 0:
                valid[:, :sx] = False
            elif sx < 0:
                valid[:, sx:] = False
            rows.append(
                {
                    "dx_um": dx,
                    "dy_um": dy,
                    "corr": masked_pearson(shifted, ref_feat, valid),
                }
            )
    return rows
