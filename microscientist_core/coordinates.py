"""Physical coordinate transforms between microscopy grids."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class GridSpec:
    """Pixel-center convention: stage(x,y) for integer indices (i,j) = (row, col)."""

    shape_yx: Tuple[int, int]
    origin_x_um: float
    origin_y_um: float
    width_um: float
    height_um: float
    x_increasing_with_col: bool = True
    y_increasing_with_row: bool = True

    @property
    def pitch_x_um(self) -> float:
        return self.width_um / self.shape_yx[1]

    @property
    def pitch_y_um(self) -> float:
        return self.height_um / self.shape_yx[0]

    def pixel_centers_um(self) -> Tuple[np.ndarray, np.ndarray]:
        rows = np.arange(self.shape_yx[0], dtype=float)
        cols = np.arange(self.shape_yx[1], dtype=float)
        if self.x_increasing_with_col:
            x = self.origin_x_um + (cols + 0.5) * self.pitch_x_um
        else:
            x = self.origin_x_um + self.width_um - (cols + 0.5) * self.pitch_x_um
        if self.y_increasing_with_row:
            y = self.origin_y_um + (rows + 0.5) * self.pitch_y_um
        else:
            y = self.origin_y_um + self.height_um - (rows + 0.5) * self.pitch_y_um
        xx, yy = np.meshgrid(x, y)
        return xx, yy

    def stage_extent(self) -> Tuple[float, float, float, float]:
        """Return (x0, x1, y0, y1) with x0 < x1, y0 < y1 in micrometres."""
        x0, x1 = self.origin_x_um, self.origin_x_um + self.width_um
        y0, y1 = self.origin_y_um, self.origin_y_um + self.height_um
        return min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)


@dataclass(frozen=True)
class Similarity2D:
    """Map moving pixel centers into reference stage coordinates, then sample."""

    scale_x: float = 1.0
    scale_y: float = 1.0
    rotation_rad: float = 0.0
    translation_x_um: float = 0.0
    translation_y_um: float = 0.0

    def apply_xy(self, x: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        c, s = np.cos(self.rotation_rad), np.sin(self.rotation_rad)
        xr = self.scale_x * (c * x - s * y) + self.translation_x_um
        yr = self.scale_y * (s * x + c * y) + self.translation_y_um
        return xr, yr


def stage_to_index(
    x_um: np.ndarray,
    y_um: np.ndarray,
    grid: GridSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    """Continuous (row, col) indices for stage coordinates (pixel-center convention)."""
    if grid.x_increasing_with_col:
        col = (x_um - grid.origin_x_um) / grid.pitch_x_um - 0.5
    else:
        col = (grid.origin_x_um + grid.width_um - x_um) / grid.pitch_x_um - 0.5
    if grid.y_increasing_with_row:
        row = (y_um - grid.origin_y_um) / grid.pitch_y_um - 0.5
    else:
        row = (grid.origin_y_um + grid.height_um - y_um) / grid.pitch_y_um - 0.5
    return row, col


def index_to_stage(
    row: np.ndarray,
    col: np.ndarray,
    grid: GridSpec,
) -> Tuple[np.ndarray, np.ndarray]:
    if grid.x_increasing_with_col:
        x = grid.origin_x_um + (col + 0.5) * grid.pitch_x_um
    else:
        x = grid.origin_x_um + grid.width_um - (col + 0.5) * grid.pitch_x_um
    if grid.y_increasing_with_row:
        y = grid.origin_y_um + (row + 0.5) * grid.pitch_y_um
    else:
        y = grid.origin_y_um + grid.height_um - (row + 0.5) * grid.pitch_y_um
    return x, y


def overlap_rectangle(
    a: GridSpec, b: GridSpec
) -> Tuple[float, float, float, float] | None:
    ax0, ax1, ay0, ay1 = a.stage_extent()
    bx0, bx1, by0, by1 = b.stage_extent()
    x0, x1 = max(ax0, bx0), min(ax1, bx1)
    y0, y1 = max(ay0, by0), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, x1, y0, y1


def sample_bilinear(
    image: np.ndarray,
    row: np.ndarray,
    col: np.ndarray,
    cval: float = np.nan,
) -> np.ndarray:
    """Bilinear sample; out-of-bounds → cval. Propagates NaNs in neighbors."""
    if image.ndim != 2:
        raise ValueError("sample_bilinear expects 2-D image")
    h, w = image.shape
    out = np.full(row.shape, cval, dtype=float)
    valid = np.isfinite(row) & np.isfinite(col)
    # Allow tiny float error at the last pixel center (extent/pitch is often binary-inexact).
    eps = 1e-6
    valid &= (row >= -eps) & (row <= h - 1 + eps) & (col >= -eps) & (col <= w - 1 + eps)
    if not np.any(valid):
        return out
    r = np.clip(row[valid], 0, h - 1)
    c = np.clip(col[valid], 0, w - 1)
    r0 = np.floor(r).astype(int)
    c0 = np.floor(c).astype(int)
    r1 = np.clip(r0 + 1, 0, h - 1)
    c1 = np.clip(c0 + 1, 0, w - 1)
    wr = r - r0
    wc = c - c0
    i00 = image[r0, c0].astype(float)
    i01 = image[r0, c1].astype(float)
    i10 = image[r1, c0].astype(float)
    i11 = image[r1, c1].astype(float)
    vals = (
        i00 * (1 - wr) * (1 - wc)
        + i01 * (1 - wr) * wc
        + i10 * wr * (1 - wc)
        + i11 * wr * wc
    )
    out[valid] = vals
    return out


def resample_moving_to_reference(
    moving: np.ndarray,
    moving_grid: GridSpec,
    reference_grid: GridSpec,
    transform: Similarity2D | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Place moving onto the reference pixel grid.

    transform maps moving stage coordinates into the shared stage frame of the
    reference grid. If None, both grids already share the same stage frame
    (nominal stage-coordinate placement).
    """
    if moving.shape != moving_grid.shape_yx:
        raise ValueError("moving shape does not match moving_grid")
    xx, yy = reference_grid.pixel_centers_um()
    # Want values of moving at reference stage points.
    # If transform maps moving→stage, invert translation-scale for sampling.
    if transform is None:
        mx, my = xx, yy
    else:
        # For translation+scale (rotation 0) invert analytically; general case
        # uses the inverse of the linear map.
        c, s = np.cos(transform.rotation_rad), np.sin(transform.rotation_rad)
        # x' = sx (c x - s y) + tx ; y' = sy (s x + c y) + ty
        # For sx==sy==scale and rotation, invert:
        dx = (xx - transform.translation_x_um) / transform.scale_x
        dy = (yy - transform.translation_y_um) / transform.scale_y
        mx = c * dx + s * dy
        my = -s * dx + c * dy
    row, col = stage_to_index(mx, my, moving_grid)
    sampled = sample_bilinear(moving, row, col)
    valid = np.isfinite(sampled)
    # Also require reference stage point inside moving extent after mapping.
    extent = moving_grid.stage_extent()
    inside = (
        (mx >= extent[0])
        & (mx <= extent[1])
        & (my >= extent[2])
        & (my <= extent[3])
    )
    valid &= inside
    return sampled, valid


def round_trip_error_um(grid: GridSpec, n: int = 50, rng: int = 0) -> float:
    """Max absolute stage error after index→stage→index→stage on random pixels."""
    rs = np.random.default_rng(rng)
    rows = rs.uniform(0, grid.shape_yx[0] - 1, size=n)
    cols = rs.uniform(0, grid.shape_yx[1] - 1, size=n)
    x, y = index_to_stage(rows, cols, grid)
    r2, c2 = stage_to_index(x, y, grid)
    x2, y2 = index_to_stage(r2, c2, grid)
    return float(np.max(np.hypot(x2 - x, y2 - y)))


def survey_window_stage_aabb(
    r0: int,
    c0: int,
    r1: int,
    c1: int,
    survey_grid: GridSpec,
) -> Tuple[float, float, float, float]:
    """Stage AABB (x0,x1,y0,y1) for a half-open survey pixel window."""
    rows = np.array([r0, r1 - 1], dtype=float)
    cols = np.array([c0, c1 - 1], dtype=float)
    xs, ys = [], []
    for r in rows:
        for c in cols:
            x, y = index_to_stage(np.array([r]), np.array([c]), survey_grid)
            xs.append(float(x[0]))
            ys.append(float(y[0]))
    x0 = min(xs) - 0.5 * survey_grid.pitch_x_um
    x1 = max(xs) + 0.5 * survey_grid.pitch_x_um
    y0 = min(ys) - 0.5 * survey_grid.pitch_y_um
    y1 = max(ys) + 0.5 * survey_grid.pitch_y_um
    return min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)


def stage_aabb_on_native_afm(
    x0: float,
    x1: float,
    y0: float,
    y1: float,
    afm_grid: GridSpec,
    *,
    physical_side_um: float | None = None,
    min_support_frac: float = 0.25,
) -> dict:
    """
    Map a requested stage window onto the native AFM index grid.

    Does **not** resize AFM, clamp requests into validity, or invent overlap.
    Outside AFM support → observable=False with empty indices.
    """
    ax0, ax1, ay0, ay1 = afm_grid.stage_extent()
    ix0, ix1 = max(x0, ax0), min(x1, ax1)
    iy0, iy1 = max(y0, ay0), min(y1, ay1)
    req_area = abs(x1 - x0) * abs(y1 - y0)
    if ix1 <= ix0 or iy1 <= iy0 or req_area <= 0:
        return {
            "observable": False,
            "support_frac": 0.0,
            "reason": "no_stage_overlap",
            "r0": None,
            "c0": None,
            "r1": None,
            "c1": None,
            "cy": None,
            "cx": None,
            "stage_aabb_um": (x0, x1, y0, y1),
        }

    # Continuous indices of AABB interior near edges (pixel-center convention)
    rows, cols = [], []
    for yy in (iy0 + 0.5 * afm_grid.pitch_y_um, iy1 - 0.5 * afm_grid.pitch_y_um):
        for xx in (ix0 + 0.5 * afm_grid.pitch_x_um, ix1 - 0.5 * afm_grid.pitch_x_um):
            r, c = stage_to_index(np.array([xx], dtype=float), np.array([yy], dtype=float), afm_grid)
            rows.append(float(r[0]))
            cols.append(float(c[0]))

    r0 = int(np.floor(min(rows)))
    r1 = int(np.ceil(max(rows))) + 1
    c0 = int(np.floor(min(cols)))
    c1 = int(np.ceil(max(cols))) + 1
    h, w = afm_grid.shape_yx
    # Intersect with native bounds without shifting the requested region to force validity
    r0_c = max(0, r0)
    c0_c = max(0, c0)
    r1_c = min(h, r1)
    c1_c = min(w, c1)
    if r1_c <= r0_c or c1_c <= c0_c:
        return {
            "observable": False,
            "support_frac": 0.0,
            "reason": "outside_afm_index_bounds",
            "r0": None,
            "c0": None,
            "r1": None,
            "c1": None,
            "cy": None,
            "cx": None,
            "stage_aabb_um": (x0, x1, y0, y1),
        }

    overlap_area = abs(ix1 - ix0) * abs(iy1 - iy0)
    support = float(overlap_area / req_area) if req_area > 0 else 0.0
    # Optional fixed physical window size on AFM (matched budgets)
    if physical_side_um is not None and physical_side_um > 0:
        side_r = max(1, int(round(physical_side_um / afm_grid.pitch_y_um)))
        side_c = max(1, int(round(physical_side_um / afm_grid.pitch_x_um)))
        cy = int(round(0.5 * (r0_c + r1_c - 1)))
        cx = int(round(0.5 * (c0_c + c1_c - 1)))
        half_r, half_c = side_r // 2, side_c // 2
        rr0, cc0 = cy - half_r, cx - half_c
        rr1, cc1 = rr0 + side_r, cc0 + side_c
        # If the matched window does not fully fit in AFM, mark unobservable — do not clamp
        if rr0 < 0 or cc0 < 0 or rr1 > h or cc1 > w:
            return {
                "observable": False,
                "support_frac": support,
                "reason": "matched_physical_window_outside_afm",
                "r0": None,
                "c0": None,
                "r1": None,
                "c1": None,
                "cy": None,
                "cx": None,
                "stage_aabb_um": (x0, x1, y0, y1),
                "requested_side_yx_px": (side_r, side_c),
            }
        r0_c, c0_c, r1_c, c1_c = rr0, cc0, rr1, cc1

    observable = support >= min_support_frac
    return {
        "observable": bool(observable),
        "support_frac": support,
        "reason": "ok" if observable else "insufficient_afm_support",
        "r0": int(r0_c),
        "c0": int(c0_c),
        "r1": int(r1_c),
        "c1": int(c1_c),
        "cy": int((r0_c + r1_c) // 2),
        "cx": int((c0_c + c1_c) // 2),
        "stage_aabb_um": (x0, x1, y0, y1),
    }


def map_survey_pick_to_native_afm(
    *,
    cy: int,
    cx: int,
    side_px: int,
    survey_grid: GridSpec,
    afm_grid: GridSpec,
    physical_side_um: float | None = None,
    min_support_frac: float = 0.25,
) -> dict:
    """Survey pixel pick → native AFM window via stage coordinates (no index normalization)."""
    half = side_px // 2
    r0, c0 = int(cy - half), int(cx - half)
    r1, c1 = r0 + side_px, c0 + side_px
    x0, x1, y0, y1 = survey_window_stage_aabb(r0, c0, r1, c1, survey_grid)
    out = stage_aabb_on_native_afm(
        x0,
        x1,
        y0,
        y1,
        afm_grid,
        physical_side_um=physical_side_um,
        min_support_frac=min_support_frac,
    )
    out["survey_window"] = {"r0": r0, "c0": c0, "r1": r1, "c1": c1, "cy": int(cy), "cx": int(cx)}
    return out
