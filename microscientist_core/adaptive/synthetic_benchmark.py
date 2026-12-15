"""Controlled synthetic benchmark for static vs adaptive planners.

Assumptions (simplified simulator — not a physical microscope model):
- Surface height is a sum of Gaussian bumps + low-amplitude noise.
- SE intensity is a noisy monotonic transform of local slope magnitude.
- BSD Gmag approximates detector-difference contrast correlated with slope.
- Optional missing AFM support via circular holes.
- Optional coordinate perturbations applied only to AFM grid indices.
- Development and test use independent RNG seeds.
Synthetic success does not establish real-instrument performance.
"""
from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage as ndi

from .features import generate_candidates, local_afm_relief
from .gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
from .replay import AdaptiveInvestigation
from ..scoring import afm_gradient_mag, top_decile_mask


@dataclass
class SyntheticWorld:
    seed: int
    h: int = 192
    w: int = 192
    pitch_um: float = 0.05
    side: int = 24
    n_bumps: int = 7
    noise_se: float = 0.04
    missing_afm_holes: int = 1
    afm_shift_px: Tuple[int, int] = (0, 0)  # (dy, dx) applied to AFM only

    def generate(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        yy, xx = np.mgrid[0 : self.h, 0 : self.w]
        height = 0.02 * rng.normal(size=(self.h, self.w))
        for _ in range(self.n_bumps):
            cy = int(rng.integers(30, self.h - 30))
            cx = int(rng.integers(30, self.w - 30))
            amp = float(rng.uniform(0.6, 1.6))
            rad = float(rng.uniform(8, 18))
            height += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2))
        # compositional region (affects SE offset only)
        comp = ((xx > self.w * 0.55) & (yy < self.h * 0.55)).astype(float)
        gy, gx = np.gradient(height, self.pitch_um, self.pitch_um)
        slope = np.hypot(gx, gy)
        se = 0.2 + 0.9 * (slope / (np.percentile(slope, 95) + 1e-8)) + 0.15 * comp
        se = se + self.noise_se * rng.normal(size=se.shape)
        # Synthetic BSD: quadrant shading from signed slopes (directionally informative)
        # plus shared intensity so detector-difference magnitude tracks topography.
        s95 = float(np.percentile(slope, 95) + 1e-8)
        gx_n = gx / s95
        gy_n = gy / s95
        base = 0.35 + 0.45 * (slope / s95)
        ne = base + 0.25 * gx_n + 0.25 * gy_n
        nw = base - 0.25 * gx_n + 0.25 * gy_n
        seq = base + 0.25 * gx_n - 0.25 * gy_n
        sw = base - 0.25 * gx_n - 0.25 * gy_n
        noise_q = 0.03 * rng.normal(size=se.shape)
        ne, nw, seq, sw = ne + noise_q, nw + noise_q, seq + noise_q, sw + noise_q
        gmag = np.hypot((ne + seq) - (nw + sw), (ne + nw) - (seq + sw))
        qsum = ne + nw + seq + sw
        afm = height.copy()
        # Expose quadrant channels for survey-only representation learning
        _quadrants = {"ne": ne, "nw": nw, "seq": seq, "sw": sw}
        # Missing support holes
        for _ in range(self.missing_afm_holes):
            cy = int(rng.integers(20, self.h - 20))
            cx = int(rng.integers(20, self.w - 20))
            rad = int(rng.integers(10, 18))
            mask = (yy - cy) ** 2 + (xx - cx) ** 2 <= rad**2
            afm = afm.astype(float)
            afm[mask] = np.nan
        # Coordinate perturbation on AFM (shift)
        dy, dx = self.afm_shift_px
        if dy or dx:
            afm = np.roll(np.roll(afm, dy, axis=0), dx, axis=1)
            # Invalidate wrapped edges
            if dy > 0:
                afm[:dy, :] = np.nan
            elif dy < 0:
                afm[dy:, :] = np.nan
            if dx > 0:
                afm[:, :dx] = np.nan
            elif dx < 0:
                afm[:, dx:] = np.nan
        return {
            "se": se,
            "gmag": gmag,
            "qsum": qsum,
            "afm": afm,
            "height": height,
            "slope": slope,
            "ne": ne,
            "nw": nw,
            "seq": seq,
            "sw": sw,
        }


def _windows_from_picks(picks: List[dict], side: int) -> List[dict]:
    out = []
    for p in picks:
        half = side // 2
        cy, cx = int(p["cy"]), int(p["cx"])
        out.append({"r0": cy - half, "c0": cx - half, "r1": cy - half + side, "c1": cx - half + side, "cy": cy, "cx": cx})
    return out


def coverage_top_decile(windows: List[dict], afm: np.ndarray, pitch_um: float) -> Dict[str, float]:
    """Scoring-only metric — must not be used inside the adaptive loop."""
    gmag = afm_gradient_mag(afm, pitch_um, pitch_um)
    valid = np.isfinite(afm)
    proxy = top_decile_mask(gmag, valid)
    n_proxy = int(proxy.sum())
    if n_proxy == 0:
        return {"coverage": float("nan"), "n_proxy": 0, "n_covered": 0}
    covered = np.zeros_like(proxy, dtype=bool)
    for w in windows:
        covered[w["r0"] : w["r1"], w["c0"] : w["c1"]] = True
    n_cov = int((covered & proxy).sum())
    return {"coverage": n_cov / n_proxy, "n_proxy": n_proxy, "n_covered": n_cov}


def cumulative_local_relief(windows: List[dict], afm: np.ndarray, side: int, pitch_um: float) -> List[float]:
    vals = []
    acc = 0.0
    for w in windows:
        st = local_afm_relief(afm, cy=w["cy"], cx=w["cx"], side=side, pitch_y_um=pitch_um, pitch_x_um=pitch_um)
        if st["observable"]:
            acc += float(st["relief"])
        vals.append(acc)
    return vals


def select_random(cands, k: int, seed: int, redundancy_um: float) -> List[dict]:
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(cands))
    picked = []
    xy = []
    for i in order:
        c = cands[int(i)]
        if any(np.hypot(c.y_um - y, c.x_um - x) < redundancy_um for y, x in xy):
            continue
        picked.append({"cy": c.cy, "cx": c.cx, "cand_id": c.cand_id, "y_um": c.y_um, "x_um": c.x_um})
        xy.append((c.y_um, c.x_um))
        if len(picked) >= k:
            break
    return picked


def select_by_score(cands, k: int, redundancy_um: float, score_fn) -> List[dict]:
    order = sorted(range(len(cands)), key=lambda i: -float(score_fn(cands[i])))
    picked, xy = [], []
    for i in order:
        c = cands[i]
        if any(np.hypot(c.y_um - y, c.x_um - x) < redundancy_um for y, x in xy):
            continue
        picked.append({"cy": c.cy, "cx": c.cx, "cand_id": c.cand_id, "y_um": c.y_um, "x_um": c.x_um})
        xy.append((c.y_um, c.x_um))
        if len(picked) >= k:
            break
    return picked


def run_synthetic_comparison(
    out_dir: Path,
    *,
    test_seeds: Sequence[int] = (101, 102, 103, 104, 105),
    budget_k: int = 5,
    side: int = 24,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    for seed in test_seeds:
        world = SyntheticWorld(seed=seed, side=side, afm_shift_px=(0, 0))
        maps = world.generate()
        cands = generate_candidates(
            se=maps["se"],
            gmag=maps["gmag"],
            qsum=maps["qsum"],
            side=side,
            pitch_y_um=world.pitch_um,
            pitch_x_um=world.pitch_um,
            stride=6,
            field_id=f"synth{seed}",
        )
        methods = {}
        # Random
        methods["random"] = select_random(cands, budget_k, seed=seed + 7, redundancy_um=1.2)
        # SE prior
        methods["se_intensity"] = select_by_score(cands, budget_k, 1.2, lambda c: c.features[0])
        # BSD Gmag prior
        methods["bsd_magnitude"] = select_by_score(cands, budget_k, 1.2, lambda c: c.features[3])
        # Equal-weight fusion-like prior
        methods["equal_weight_fusion"] = select_by_score(
            cands, budget_k, 1.2, lambda c: 0.5 * c.features[0] + 0.5 * c.features[3]
        )
        # Static GP (batch UCB from prior)
        gp = AdaptiveGPPlanner(cands, AdaptiveGPConfig(seed=seed, lengthscale_um=1.5, beta=1.5, redundancy_um=1.2))
        methods["static_gp"] = gp.static_topk(budget_k)
        # Adaptive GP sequential
        inv = AdaptiveInvestigation(
            field_id=f"synth{seed}",
            se=maps["se"],
            afm=maps["afm"],
            gmag=maps["gmag"],
            qsum=maps["qsum"],
            pitch_y_um=world.pitch_um,
            pitch_x_um=world.pitch_um,
            side=side,
            budget_k=budget_k,
            stride=6,
            config=AdaptiveGPConfig(seed=seed, lengthscale_um=1.5, beta=1.5, redundancy_um=1.2),
            label="SYNTHETIC_BENCHMARK",
        )
        t0 = time.time()
        summary = inv.run_automatic()
        adaptive_picks = [{"cy": s["proposed"]["cy"], "cx": s["proposed"]["cx"]} for s in summary["steps"]]
        methods["adaptive_gp"] = adaptive_picks
        adaptive_runtime = time.time() - t0

        for name, picks in methods.items():
            wins = _windows_from_picks(picks, side)
            cov = coverage_top_decile(wins, maps["afm"], world.pitch_um)
            cum = cumulative_local_relief(wins, maps["afm"], side, world.pitch_um)
            for k in range(1, len(wins) + 1):
                cov_k = coverage_top_decile(wins[:k], maps["afm"], world.pitch_um)
                rows.append(
                    {
                        "seed": seed,
                        "method": name,
                        "K": k,
                        "coverage": cov_k["coverage"],
                        "cumulative_local_relief": cum[k - 1] if cum else float("nan"),
                        "n_proxy": cov_k["n_proxy"],
                        "runtime_s": adaptive_runtime if name == "adaptive_gp" else "",
                        "label": "SYNTHETIC_BENCHMARK",
                    }
                )
            # also store K=budget summary already covered

        # Shifted AFM ablation (registration sensitivity exploratory)
        world_shift = SyntheticWorld(seed=seed, side=side, afm_shift_px=(2, 1))
        maps_s = world_shift.generate()
        inv_s = AdaptiveInvestigation(
            field_id=f"synth{seed}_shift",
            se=maps_s["se"],
            afm=maps_s["afm"],
            gmag=maps_s["gmag"],
            qsum=maps_s["qsum"],
            pitch_y_um=world_shift.pitch_um,
            pitch_x_um=world_shift.pitch_um,
            side=side,
            budget_k=budget_k,
            stride=6,
            config=AdaptiveGPConfig(seed=seed, lengthscale_um=1.5, beta=1.5, redundancy_um=1.2),
            label="SYNTHETIC_REGISTRATION_PERTURBATION",
        )
        sum_s = inv_s.run_automatic()
        picks_s = [{"cy": s["proposed"]["cy"], "cx": s["proposed"]["cx"]} for s in sum_s["steps"]]
        wins_s = _windows_from_picks(picks_s, side)
        cov_s = coverage_top_decile(wins_s, maps_s["afm"], world_shift.pitch_um)
        rows.append(
            {
                "seed": seed,
                "method": "adaptive_gp_afm_shift",
                "K": budget_k,
                "coverage": cov_s["coverage"],
                "cumulative_local_relief": cumulative_local_relief(wins_s, maps_s["afm"], side, world_shift.pitch_um)[-1],
                "n_proxy": cov_s["n_proxy"],
                "runtime_s": "",
                "label": "SYNTHETIC_REGISTRATION_PERTURBATION",
            }
        )

    # Write CSV
    path = out_dir / "synthetic_method_comparison.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate K=5 means
    agg = []
    methods = sorted({r["method"] for r in rows if r["K"] == budget_k and "shift" not in r["method"]})
    for m in methods:
        vals = [float(r["coverage"]) for r in rows if r["method"] == m and int(r["K"]) == budget_k and np.isfinite(r["coverage"])]
        agg.append({"method": m, "K": budget_k, "mean_coverage": float(np.mean(vals)), "std_coverage": float(np.std(vals)), "n_seeds": len(vals)})
    agg_path = out_dir / "synthetic_aggregate_K5.csv"
    with agg_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)

    assumptions = {
        "simulator": "SyntheticWorld",
        "assumptions": [
            "Height = Gaussian bumps + noise",
            "SE ≈ noisy transform of slope (+ compositional offset)",
            "BSD Gmag from synthetic quadrant differences",
            "Independent test seeds; development seed reserved separately",
            "Synthetic success ≠ real-instrument performance",
        ],
        "test_seeds": list(test_seeds),
        "budget_K": budget_k,
        "artifacts": [str(path), str(agg_path)],
    }
    (out_dir / "assumptions.json").write_text(json.dumps(assumptions, indent=2))
    return {"rows": rows, "aggregate": agg, "assumptions": assumptions}
