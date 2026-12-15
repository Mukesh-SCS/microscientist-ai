"""Physics-informed residual GP with development-selected reliability gate.

Classical survey score = prior mean. GP learns residual AFM-relief corrections.
Learned embeddings may contribute only when a development reliability gate opens;
otherwise learned weight is exactly zero.

Frozen after development GO/NO-GO — do not retune on test.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np

from microscientist_core.adaptive.features import Candidate, local_afm_relief
from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner


@dataclass(frozen=True)
class ReliabilityGateConfig:
    """Development-selected; freeze before independent evaluation."""

    version: str = "reliability_gated_v1"
    # Minimum Spearman of learned features vs residual relief on development to enable learned kernel
    min_learned_spearman: float = 0.15
    # Learned feature mixing weight in [0,1]; 0 = classical-only residual GP
    learned_weight: float = 0.0
    # Budget-aware exploration: beta_k = beta0 * (remaining/budget)^gamma
    beta0: float = 1.5
    beta_gamma: float = 1.0
    lengthscale_um: float = 1.5
    # Feature lengthscale for residual classical features (after z-score)
    classical_feature_ls: float = 1.5
    learned_feature_ls: float = 3.0  # wider to avoid high-D collapse
    noise_variance: float = 0.05
    redundancy_um: float = 1.2
    seed: int = 0
    go: bool = False
    go_reason: str = ""


def classical_prior(c: Candidate) -> float:
    return float(c.prior_score)


class ResidualGPPlanner:
    """GP on residuals y - prior(x); predictive mean = prior + residual_mean."""

    def __init__(
        self,
        candidates: Sequence[Candidate],
        gate: ReliabilityGateConfig,
        learned_feats: Optional[np.ndarray] = None,
    ):
        self.candidates = list(candidates)
        self.gate = gate
        self._by_id = {c.cand_id: c for c in self.candidates}
        self.observed_ids: List[str] = []
        self.unobservable_ids: List[str] = []
        self.budget_k = 5
        self.steps_done = 0

        C = np.stack([c.features for c in self.candidates], axis=0)
        self._c_mean = np.nanmean(C, axis=0)
        self._c_std = np.nanstd(C, axis=0) + 1e-8
        self.C = (C - self._c_mean) / self._c_std

        w = float(gate.learned_weight) if gate.go else 0.0
        if learned_feats is not None and w > 0 and learned_feats.shape[0] == len(self.candidates):
            L = np.asarray(learned_feats, dtype=float)
            self._l_mean = np.nanmean(L, axis=0)
            self._l_std = np.nanstd(L, axis=0) + 1e-8
            self.L = (L - self._l_mean) / self._l_std
            self.use_learned = True
            self.w_learned = w
        else:
            self.L = np.zeros((len(self.candidates), 1))
            self.use_learned = False
            self.w_learned = 0.0

        self.priors = np.asarray([classical_prior(c) for c in self.candidates], dtype=float)
        self.xs = np.zeros((0, 2))
        self.Fc = np.zeros((0, self.C.shape[1]))
        self.Fl = np.zeros((0, self.L.shape[1]))
        self.resid = np.zeros((0,))

    def _beta(self) -> float:
        remaining = max(self.budget_k - self.steps_done, 1)
        return float(self.gate.beta0 * (remaining / self.budget_k) ** self.gate.beta_gamma)

    def _kernel(self, xy_a, fc_a, fl_a, xy_b, fc_b, fl_b):
        g = self.gate
        dy = xy_a[:, None, 0] - xy_b[None, :, 0]
        dx = xy_a[:, None, 1] - xy_b[None, :, 1]
        ks = np.exp(-0.5 * ((dy / g.lengthscale_um) ** 2 + (dx / g.lengthscale_um) ** 2))
        dfc = fc_a[:, None, :] - fc_b[None, :, :]
        kc = np.exp(-0.5 * np.sum((dfc / g.classical_feature_ls) ** 2, axis=-1))
        k = ks * kc
        if self.use_learned and self.w_learned > 0:
            dfl = fl_a[:, None, :] - fl_b[None, :, :]
            kl = np.exp(-0.5 * np.sum((dfl / g.learned_feature_ls) ** 2, axis=-1))
            k = (1.0 - self.w_learned) * k + self.w_learned * (ks * kl)
        return k

    def observe(self, cand_id: str, relief: float, *, observable: bool) -> None:
        self.steps_done += 1
        if not observable or not np.isfinite(relief):
            self.unobservable_ids.append(cand_id)
            return
        idx = next(i for i, c in enumerate(self.candidates) if c.cand_id == cand_id)
        c = self.candidates[idx]
        self.observed_ids.append(cand_id)
        xy = np.array([[c.y_um, c.x_um]])
        r = float(relief) - float(self.priors[idx])
        if self.resid.size == 0:
            self.xs, self.Fc, self.Fl, self.resid = xy, self.C[idx : idx + 1], self.L[idx : idx + 1], np.array([r])
        else:
            self.xs = np.vstack([self.xs, xy])
            self.Fc = np.vstack([self.Fc, self.C[idx : idx + 1]])
            self.Fl = np.vstack([self.Fl, self.L[idx : idx + 1]])
            self.resid = np.concatenate([self.resid, [r]])

    def predict(self) -> Dict[str, np.ndarray]:
        n = len(self.candidates)
        mean = self.priors.copy()
        var = np.full(n, 1.0)
        if self.resid.size == 0:
            return {"mean": mean, "std": np.sqrt(var), "prior": self.priors.copy()}
        K = self._kernel(self.xs, self.Fc, self.Fl, self.xs, self.Fc, self.Fl)
        K = K + self.gate.noise_variance * np.eye(len(self.resid))
        try:
            L = np.linalg.cholesky(K + 1e-8 * np.eye(len(self.resid)))
        except np.linalg.LinAlgError:
            L = np.linalg.cholesky(K + 1e-4 * np.eye(len(self.resid)))
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, self.resid))
        Xs = np.array([[c.y_um, c.x_um] for c in self.candidates])
        Ks = self._kernel(Xs, self.C, self.L, self.xs, self.Fc, self.Fl)
        resid_mean = Ks @ alpha
        v = np.linalg.solve(L, Ks.T)
        var = np.maximum(1.0 - np.sum(v * v, axis=0), 1e-12)
        return {"mean": self.priors + resid_mean, "std": np.sqrt(var), "prior": self.priors.copy()}

    def propose_next(self) -> Optional[dict]:
        pred = self.predict()
        beta = self._beta()
        blocked = set(self.observed_ids) | set(self.unobservable_ids)
        picked = [self._by_id[i] for i in blocked if i in self._by_id]
        best_i, best_ucb = None, -1e99
        for i, c in enumerate(self.candidates):
            if c.cand_id in blocked:
                continue
            if any(np.hypot(c.y_um - p.y_um, c.x_um - p.x_um) < self.gate.redundancy_um for p in picked):
                continue
            ucb = float(pred["mean"][i] + beta * pred["std"][i])
            if ucb > best_ucb:
                best_ucb, best_i = ucb, i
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
            "mean": float(pred["mean"][best_i]),
            "std": float(pred["std"][best_i]),
            "ucb": best_ucb,
            "beta": beta,
            "prior": float(pred["prior"][best_i]),
        }


def run_residual_budget(
    candidates: Sequence[Candidate],
    afm: np.ndarray,
    side: int,
    pitch: float,
    gate: ReliabilityGateConfig,
    *,
    budget_k: int = 5,
    learned_feats: Optional[np.ndarray] = None,
    static_after_init: bool = False,
) -> dict:
    """Sequential residual-GP acquisition with lock-equivalent observe loop."""
    gp = ResidualGPPlanner(candidates, gate, learned_feats=learned_feats)
    gp.budget_k = budget_k
    steps = []
    static_queue: List[dict] = []
    for step in range(budget_k):
        if static_after_init and step == 1 and steps:
            # Freeze ranking after shared init using current posterior UCB
            pred = gp.predict()
            beta = gp._beta()
            order = np.argsort(-(pred["mean"] + beta * pred["std"]))
            blocked = set(gp.observed_ids) | set(gp.unobservable_ids)
            for i in order:
                c = gp.candidates[int(i)]
                if c.cand_id in blocked:
                    continue
                static_queue.append({"cand_id": c.cand_id, "cy": c.cy, "cx": c.cx, "r0": c.r0, "c0": c.c0, "r1": c.r1, "c1": c.c1})
                if len(static_queue) >= budget_k - 1:
                    break
        if static_after_init and step >= 1 and static_queue:
            prop = static_queue.pop(0)
        else:
            prop = gp.propose_next()
        if prop is None:
            break
        st = local_afm_relief(afm, cy=int(prop["cy"]), cx=int(prop["cx"]), side=side, pitch_y_um=pitch, pitch_x_um=pitch)
        obs = bool(st["observable"])
        relief = float(st["relief"]) if obs else float("nan")
        gp.observe(prop["cand_id"], relief, observable=obs)
        steps.append({"cand_id": prop["cand_id"], "cy": prop["cy"], "cx": prop["cx"], "observable": obs, "relief": None if not obs else relief})
    return {"steps": steps, "gate": gate, "n_unobservable": sum(1 for s in steps if not s["observable"])}
