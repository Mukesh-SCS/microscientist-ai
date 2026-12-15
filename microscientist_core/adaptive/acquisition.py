"""UCB acquisition and static ranking helpers."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from .gp_planner import AdaptiveGPPlanner
from .features import Candidate


def ucb_scores(planner: AdaptiveGPPlanner) -> np.ndarray:
    pred = planner.predict()
    return pred["mean"] + planner.config.beta * pred["std"]


def propose_ucb(planner: AdaptiveGPPlanner) -> Optional[Dict[str, object]]:
    return planner.propose_next()


def static_rank_after_init(planner: AdaptiveGPPlanner, k: int) -> List[Dict[str, object]]:
    """Freeze ranking after current posterior (used for static GP with shared init obs)."""
    return planner.static_topk(k)


def abstain_if_flat(planner: AdaptiveGPPlanner, min_std: float = 1e-6) -> bool:
    """Explicit abstention signal when posterior is degenerate."""
    pred = planner.predict()
    return bool(np.nanmax(pred["std"]) < min_std and len(planner.observed_ids) == 0)
