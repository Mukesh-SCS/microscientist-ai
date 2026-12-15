"""Gaussian-process sequential planner with UCB acquisition (numpy)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import Candidate


@dataclass
class AdaptiveGPConfig:
    lengthscale_um: float = 2.0
    signal_variance: float = 1.0
    noise_variance: float = 0.05
    beta: float = 1.5
    redundancy_um: float = 1.5
    seed: int = 0
    use_feature_kernel: bool = True
    feature_lengthscale: float = 1.0


@dataclass
class GPState:
    xs_um: np.ndarray  # (n, 2) y,x
    feats: np.ndarray  # (n, D)
    ys: np.ndarray  # (n,)
    prior_offset: float = 0.0


class AdaptiveGPPlanner:
    """Exact GP on observed points; predictions only on candidate set."""

    def __init__(self, candidates: Sequence[Candidate], config: Optional[AdaptiveGPConfig] = None):
        self.config = config or AdaptiveGPConfig()
        self.candidates = list(candidates)
        self._by_id = {c.cand_id: c for c in self.candidates}
        self.observed_ids: List[str] = []
        self.unobservable_ids: List[str] = []
        self.state = GPState(
            xs_um=np.zeros((0, 2), dtype=float),
            feats=np.zeros((0, self.candidates[0].features.size if self.candidates else 1), dtype=float),
            ys=np.zeros((0,), dtype=float),
        )
        # Standardize features using candidate population (survey-only)
        F = np.stack([c.features for c in self.candidates], axis=0) if self.candidates else np.zeros((0, 1))
        self._f_mean = np.nanmean(F, axis=0) if F.size else 0.0
        self._f_std = np.nanstd(F, axis=0) + 1e-8
        priors = np.asarray([c.prior_score for c in self.candidates], dtype=float)
        self._prior_mean = float(np.nanmean(priors)) if priors.size else 0.0
        self._prior_std = float(np.nanstd(priors) + 1e-8)

    def _norm_feats(self, feats: np.ndarray) -> np.ndarray:
        return (feats - self._f_mean) / self._f_std

    def _kernel(self, a_xy: np.ndarray, a_f: np.ndarray, b_xy: np.ndarray, b_f: np.ndarray) -> np.ndarray:
        cfg = self.config
        # a_xy (n,2), b_xy (m,2)
        dy = a_xy[:, None, 0] - b_xy[None, :, 0]
        dx = a_xy[:, None, 1] - b_xy[None, :, 1]
        d2 = (dy / cfg.lengthscale_um) ** 2 + (dx / cfg.lengthscale_um) ** 2
        k = cfg.signal_variance * np.exp(-0.5 * d2)
        if cfg.use_feature_kernel and a_f.size and b_f.size:
            df = a_f[:, None, :] - b_f[None, :, :]
            d2f = np.sum((df / cfg.feature_lengthscale) ** 2, axis=-1)
            k = k * np.exp(-0.5 * d2f)
        return k

    def observe(self, cand_id: str, relief: float, *, observable: bool) -> None:
        if not observable or not np.isfinite(relief):
            self.unobservable_ids.append(cand_id)
            return
        c = self._by_id[cand_id]
        self.observed_ids.append(cand_id)
        xy = np.array([[c.y_um, c.x_um]], dtype=float)
        ft = self._norm_feats(c.features.reshape(1, -1))
        y = np.array([relief], dtype=float)
        if self.state.ys.size == 0:
            self.state = GPState(xs_um=xy, feats=ft, ys=y)
        else:
            self.state = GPState(
                xs_um=np.vstack([self.state.xs_um, xy]),
                feats=np.vstack([self.state.feats, ft]),
                ys=np.concatenate([self.state.ys, y]),
            )

    def predict(self) -> Dict[str, np.ndarray]:
        n = len(self.candidates)
        mean = np.full(n, self._prior_mean, dtype=float)
        var = np.full(n, self.config.signal_variance, dtype=float)
        if self.state.ys.size == 0:
            # Prior only: bias mean toward survey prior scores
            mean = np.asarray([c.prior_score for c in self.candidates], dtype=float)
            mean = self._prior_mean + (mean - self._prior_mean)
            return {"mean": mean, "var": var, "std": np.sqrt(np.maximum(var, 1e-12))}

        X = self.state.xs_um
        F = self.state.feats
        y = self.state.ys
        K = self._kernel(X, F, X, F) + self.config.noise_variance * np.eye(len(y))
        # Stabilize
        jitter = 1e-8
        try:
            L = np.linalg.cholesky(K + jitter * np.eye(len(y)))
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(K + 1e-4 * np.eye(len(y)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y - self._prior_mean))

        Xs = np.array([[c.y_um, c.x_um] for c in self.candidates], dtype=float)
        Fs = self._norm_feats(np.stack([c.features for c in self.candidates], axis=0))
        Ks = self._kernel(Xs, Fs, X, F)  # (n, n_obs)
        mean = self._prior_mean + Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = np.maximum(self.config.signal_variance - np.sum(v * v, axis=0), 1e-12)
        return {"mean": mean, "var": var, "std": np.sqrt(var)}

    def _blocked(self) -> set:
        blocked = set(self.observed_ids) | set(self.unobservable_ids)
        # Spatial redundancy vs observed + already picked unobs
        picked = [self._by_id[i] for i in list(blocked) if i in self._by_id]
        for c in self.candidates:
            for p in picked:
                d = np.hypot(c.y_um - p.y_um, c.x_um - p.x_um)
                if d < self.config.redundancy_um:
                    blocked.add(c.cand_id)
        return blocked

    def propose_next(self) -> Optional[Dict[str, object]]:
        pred = self.predict()
        blocked = self._blocked()
        best_i = None
        best_ucb = -1e99
        for i, c in enumerate(self.candidates):
            if c.cand_id in blocked:
                continue
            ucb = float(pred["mean"][i] + self.config.beta * pred["std"][i])
            if ucb > best_ucb:
                best_ucb = ucb
                best_i = i
        if best_i is None:
            return None
        c = self.candidates[best_i]
        return {
            "cand_id": c.cand_id,
            "cy": c.cy,
            "cx": c.cx,
            "r0": c.r0,
            "c0": c.c0,
            "r1": c.r1,
            "c1": c.c1,
            "y_um": c.y_um,
            "x_um": c.x_um,
            "mean": float(pred["mean"][best_i]),
            "std": float(pred["std"][best_i]),
            "ucb": best_ucb,
            "prior_score": c.prior_score,
        }

    def static_topk(self, k: int) -> List[Dict[str, object]]:
        """Batch UCB without sequential updates (static GP / prior-UCB)."""
        pred = self.predict()
        order = np.argsort(-(pred["mean"] + self.config.beta * pred["std"]))
        picked: List[Dict[str, object]] = []
        picked_xy: List[Tuple[float, float]] = [(self._by_id[i].y_um, self._by_id[i].x_um) for i in self.observed_ids + self.unobservable_ids if i in self._by_id]
        blocked = set(self.observed_ids) | set(self.unobservable_ids)
        for i in order:
            c = self.candidates[int(i)]
            if c.cand_id in blocked:
                continue
            if any(np.hypot(c.y_um - y, c.x_um - x) < self.config.redundancy_um for y, x in picked_xy):
                continue
            picked.append(
                {
                    "cand_id": c.cand_id,
                    "cy": c.cy,
                    "cx": c.cx,
                    "r0": c.r0,
                    "c0": c.c0,
                    "r1": c.r1,
                    "c1": c.c1,
                    "y_um": c.y_um,
                    "x_um": c.x_um,
                    "mean": float(pred["mean"][int(i)]),
                    "std": float(pred["std"][int(i)]),
                    "ucb": float(pred["mean"][int(i)] + self.config.beta * pred["std"][int(i)]),
                }
            )
            picked_xy.append((c.y_um, c.x_um))
            if len(picked) >= k:
                break
        return picked

    def prediction_maps_on_candidates(self) -> Dict[str, List[dict]]:
        pred = self.predict()
        rows = []
        for i, c in enumerate(self.candidates):
            rows.append(
                {
                    "cand_id": c.cand_id,
                    "cy": c.cy,
                    "cx": c.cx,
                    "y_um": c.y_um,
                    "x_um": c.x_um,
                    "mean": float(pred["mean"][i]),
                    "std": float(pred["std"][i]),
                    "ucb": float(pred["mean"][i] + self.config.beta * pred["std"][i]),
                }
            )
        return {"candidates": rows}
