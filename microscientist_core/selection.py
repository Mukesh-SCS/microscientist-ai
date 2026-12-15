"""Matched-budget window selection on survey score maps."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
from scipy import ndimage as ndi

from .protocol import window_contained


def eligible_center_mask(
    shape_yx: Tuple[int, int],
    side: int,
    allowed_rows: Optional[Tuple[int, int]],
) -> np.ndarray:
    """Boolean mask of centers whose half-open window is fully contained."""
    h, w = shape_yx
    half = side // 2
    mask = np.zeros((h, w), dtype=bool)
    y0, y1 = half, h - half
    x0, x1 = half, w - half
    if y0 >= y1 or x0 >= x1:
        return mask
    mask[y0:y1, x0:x1] = True
    if allowed_rows is not None:
        # window rows [cy-half, cy-half+side) must lie in allowed_rows
        r_lo, r_hi = allowed_rows
        cy_min = r_lo + half
        cy_max = r_hi - half  # exclusive upper for center such that r1 <= r_hi
        if cy_min >= cy_max:
            return np.zeros((h, w), dtype=bool)
        row_ok = np.zeros(h, dtype=bool)
        row_ok[cy_min:cy_max] = True
        mask &= row_ok[:, None]
    return mask


def window_mean_map(score: np.ndarray, side: int) -> np.ndarray:
    """Nan-aware mean over side×side windows, indexed at window centers."""
    finite = np.isfinite(score)
    fill = np.nan_to_num(score, nan=0.0)
    weight = finite.astype(float)
    sum_map = ndi.uniform_filter(fill, size=side, mode="constant", cval=0.0) * (side * side)
    cnt_map = ndi.uniform_filter(weight, size=side, mode="constant", cval=0.0) * (side * side)
    out = np.full(score.shape, np.nan, dtype=float)
    ok = cnt_map > 0
    out[ok] = sum_map[ok] / cnt_map[ok]
    return out


def window_mean(score: np.ndarray, cy: int, cx: int, side: int) -> float:
    half = side // 2
    r0, c0 = cy - half, cx - half
    patch = score[r0 : r0 + side, c0 : c0 + side]
    if patch.size != side * side:
        return float("nan")
    if not np.isfinite(patch).any():
        return float("nan")
    return float(np.nanmean(patch))


def _select_random_efficient(
    elig: np.ndarray,
    *,
    k: int,
    side: int,
    seed: int,
    max_draws: int = 500_000,
) -> List[dict]:
    """Sample eligible centers without materializing a full permutation."""
    ys, xs = np.where(elig)
    n = len(ys)
    if n == 0:
        return []
    half = side // 2
    sep = 5 * half
    rng = np.random.default_rng(seed)
    picked: List[dict] = []
    picked_yx: List[Tuple[int, int]] = []
    # Shuffle indices in chunks to avoid allocating huge order arrays when n is large
    order = rng.permutation(n) if n <= max_draws else rng.choice(n, size=max_draws, replace=False)
    for idx in order:
        y, x = int(ys[idx]), int(xs[idx])
        ok = True
        for py, px in picked_yx:
            if max(abs(y - py), abs(x - px)) <= sep:
                ok = False
                break
        if not ok:
            continue
        picked.append(
            {
                "rank": len(picked) + 1,
                "y": y,
                "x": x,
                "r0": int(y - half),
                "c0": int(x - half),
                "r1": int(y - half + side),
                "c1": int(x - half + side),
                "side_px": int(side),
                "score": float("nan"),
            }
        )
        picked_yx.append((y, x))
        if len(picked) >= k:
            break
    return picked


def _greedy_pick(
    ranked_yx: np.ndarray,
    scores: np.ndarray,
    *,
    k: int,
    side: int,
    random_policy: bool,
) -> List[dict]:
    """Greedy Chebyshev suppression on pre-ranked (N,2) centers."""
    half = side // 2
    sep = 5 * half
    picked: List[dict] = []
    picked_yx: List[Tuple[int, int]] = []
    for y, x in ranked_yx:
        y, x = int(y), int(x)
        ok = True
        for py, px in picked_yx:
            if max(abs(y - py), abs(x - px)) <= sep:
                ok = False
                break
        if not ok:
            continue
        s = float(scores[y, x]) if not random_policy else float("nan")
        picked.append(
            {
                "rank": len(picked) + 1,
                "y": y,
                "x": x,
                "r0": int(y - half),
                "c0": int(x - half),
                "r1": int(y - half + side),
                "c1": int(x - half + side),
                "side_px": int(side),
                "score": s,
            }
        )
        picked_yx.append((y, x))
        if len(picked) >= k:
            break
    return picked


def select_topk(
    score: np.ndarray,
    *,
    k: int,
    side: int,
    allowed_rows: Optional[Tuple[int, int]],
    seed: int = 20261215,
    random_policy: bool = False,
) -> List[dict]:
    """
    Select K half-open windows. Chebyshev separation strictly > 5*(side//2)
    (implemented as reject if max(|dy|,|dx|) <= 5*half).
    Tie-break: higher score, then smaller row, then smaller col.
    """
    h, w = score.shape
    elig = eligible_center_mask((h, w), side, allowed_rows)
    if not elig.any():
        return []

    if random_policy:
        return _select_random_efficient(
            elig, k=k, side=side, seed=seed
        )

    means = window_mean_map(score, side)
    # Require finite window mean and eligibility (shared survey-only constraint)
    means = np.where(elig & np.isfinite(means), means, np.nan)
    # Also require the window to contain at least one finite score pixel (cnt handled in mean map)
    ys, xs = np.where(np.isfinite(means))
    if len(ys) == 0:
        return []
    vals = means[ys, xs]
    # sort: -score, then y, then x (stable tie-break)
    order = np.lexsort((xs, ys, -vals))
    ranked = np.column_stack([ys[order], xs[order]])
    return _greedy_pick(ranked, means, k=k, side=side, random_policy=False)


def select_random_many(
    shape_yx: Tuple[int, int],
    *,
    k: int,
    side: int,
    allowed_rows: Optional[Tuple[int, int]],
    base_seed: int,
    n_reps: int,
) -> List[List[dict]]:
    dummy = np.zeros(shape_yx, dtype=float)
    return [
        select_topk(
            dummy,
            k=k,
            side=side,
            allowed_rows=allowed_rows,
            seed=base_seed + i,
            random_policy=True,
        )
        for i in range(n_reps)
    ]


def prefix_windows(windows: List[dict], k: int) -> List[dict]:
    """Budget sensitivity: first k of a frozen ranked sequence."""
    out = []
    for i, w in enumerate(windows[:k]):
        d = dict(w)
        d["rank"] = i + 1
        out.append(d)
    return out
