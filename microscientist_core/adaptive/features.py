"""Region-level SEM/BSD feature extraction (survey-only)."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi


@dataclass(frozen=True)
class Candidate:
    cand_id: str
    cy: int
    cx: int
    r0: int
    c0: int
    r1: int
    c1: int
    y_um: float
    x_um: float
    features: np.ndarray  # (D,)
    prior_score: float


def _patch_stats(arr: np.ndarray, r0: int, c0: int, r1: int, c1: int) -> Tuple[float, float, float]:
    p = arr[r0:r1, c0:c1]
    finite = p[np.isfinite(p)]
    if finite.size == 0:
        return float("nan"), float("nan"), float("nan")
    return float(np.mean(finite)), float(np.std(finite)), float(np.percentile(finite, 90))


def extract_region_features(
    *,
    se: np.ndarray,
    gmag: Optional[np.ndarray],
    qsum: Optional[np.ndarray],
    cy: int,
    cx: int,
    side: int,
) -> Tuple[np.ndarray, float]:
    half = side // 2
    r0, c0 = cy - half, cx - half
    r1, c1 = r0 + side, c0 + side
    se_m, se_s, se_p = _patch_stats(se, r0, c0, r1, c1)
    feats = [se_m, se_s, se_p]
    prior = se_m if np.isfinite(se_m) else 0.0
    if gmag is not None:
        gm, gs, gp = _patch_stats(gmag, r0, c0, r1, c1)
        feats.extend([gm, gs, gp])
        if np.isfinite(gm):
            prior = 0.5 * prior + 0.5 * gm
    else:
        feats.extend([0.0, 0.0, 0.0])
    if qsum is not None:
        qm, qs, qp = _patch_stats(qsum, r0, c0, r1, c1)
        feats.extend([qm, qs, qp])
    else:
        feats.extend([0.0, 0.0, 0.0])
    # Local SE gradient energy
    gy, gx = np.gradient(np.nan_to_num(se, nan=0.0))
    gE, _, _ = _patch_stats(np.hypot(gx, gy), r0, c0, r1, c1)
    feats.append(gE if np.isfinite(gE) else 0.0)
    return np.asarray(feats, dtype=float), float(prior)


def generate_candidates(
    *,
    se: np.ndarray,
    gmag: Optional[np.ndarray],
    qsum: Optional[np.ndarray],
    side: int,
    pitch_y_um: float,
    pitch_x_um: float,
    stride: int = 8,
    origin_y_um: float = 0.0,
    origin_x_um: float = 0.0,
    field_id: str = "field",
) -> List[Candidate]:
    h, w = se.shape
    half = side // 2
    out: List[Candidate] = []
    for cy in range(half, h - half, max(1, stride)):
        for cx in range(half, w - half, max(1, stride)):
            feats, prior = extract_region_features(se=se, gmag=gmag, qsum=qsum, cy=cy, cx=cx, side=side)
            if not np.isfinite(feats).all():
                continue
            r0, c0 = cy - half, cx - half
            out.append(
                Candidate(
                    cand_id=f"{field_id}:c{cy}_{cx}",
                    cy=cy,
                    cx=cx,
                    r0=r0,
                    c0=c0,
                    r1=r0 + side,
                    c1=c0 + side,
                    y_um=origin_y_um + cy * pitch_y_um,
                    x_um=origin_x_um + cx * pitch_x_um,
                    features=feats,
                    prior_score=prior,
                )
            )
    return out


def local_afm_relief(
    afm: np.ndarray,
    *,
    cy: int,
    cx: int,
    side: int,
    pitch_y_um: float,
    pitch_x_um: float,
    support_frac_min: float = 0.25,
) -> Dict[str, float]:
    """Locally observable AFM relief statistic for sequential learning (not top-decile)."""
    half = side // 2
    r0, c0 = cy - half, cx - half
    r1, c1 = r0 + side, c0 + side
    if r0 < 0 or c0 < 0 or r1 > afm.shape[0] or c1 > afm.shape[1]:
        return {"observable": 0.0, "relief": float("nan"), "support_frac": 0.0}
    patch = afm[r0:r1, c0:c1]
    finite = np.isfinite(patch)
    support = float(finite.mean()) if patch.size else 0.0
    if support < support_frac_min or not finite.any():
        return {"observable": 0.0, "relief": float("nan"), "support_frac": support}
    fill = np.nanmedian(patch[finite])
    sm = ndi.gaussian_filter(np.nan_to_num(patch, nan=fill), sigma=1.0)
    gy, gx = np.gradient(sm, pitch_y_um, pitch_x_um)
    relief = float(np.mean(np.hypot(gx, gy)[finite]))
    return {"observable": 1.0, "relief": relief, "support_frac": support}


def local_afm_relief_native_window(
    afm: np.ndarray,
    *,
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    pitch_y_um: float,
    pitch_x_um: float,
    support_frac_min: float = 0.25,
) -> Dict[str, float]:
    """Relief on an explicit native AFM index window (no survey-index assumption)."""
    if r0 < 0 or c0 < 0 or r1 > afm.shape[0] or c1 > afm.shape[1] or r1 <= r0 or c1 <= c0:
        return {"observable": 0.0, "relief": float("nan"), "support_frac": 0.0}
    patch = afm[r0:r1, c0:c1]
    finite = np.isfinite(patch)
    support = float(finite.mean()) if patch.size else 0.0
    if support < support_frac_min or not finite.any():
        return {"observable": 0.0, "relief": float("nan"), "support_frac": support}
    fill = np.nanmedian(patch[finite])
    sm = ndi.gaussian_filter(np.nan_to_num(patch, nan=fill), sigma=1.0)
    gy, gx = np.gradient(sm, pitch_y_um, pitch_x_um)
    relief = float(np.mean(np.hypot(gx, gy)[finite]))
    return {"observable": 1.0, "relief": relief, "support_frac": support}
