"""Scoring-only evaluation helpers (never used inside the adaptive loop)."""
from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np

from ..scoring import afm_gradient_mag, top_decile_mask
from .features import local_afm_relief


def coverage_top_decile(windows: List[dict], afm: np.ndarray, pitch_um: float) -> Dict[str, float]:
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


def auc_coverage(coverages_by_k: Sequence[float]) -> float:
    if not coverages_by_k:
        return float("nan")
    xs = np.arange(1, len(coverages_by_k) + 1, dtype=float)
    return float(np.trapz(coverages_by_k, xs) / xs[-1])


def spearman_rank(pred: np.ndarray, truth: np.ndarray) -> float:
    m = np.isfinite(pred) & np.isfinite(truth)
    if m.sum() < 5:
        return float("nan")
    pr = pred[m].argsort().argsort().astype(float)
    tr = truth[m].argsort().argsort().astype(float)
    return float(np.corrcoef(pr, tr)[0, 1])


def paired_bootstrap_ci(deltas: Sequence[float], n_boot: int = 1000, seed: int = 0, alpha: float = 0.05):
    rng = np.random.default_rng(seed)
    d = np.asarray(list(deltas), dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return {"mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    boots = []
    for _ in range(n_boot):
        sample = rng.choice(d, size=d.size, replace=True)
        boots.append(float(np.mean(sample)))
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean": float(np.mean(d)), "lo": float(lo), "hi": float(hi), "n": int(d.size)}
