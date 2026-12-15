"""GP surrogate wrappers — spatial / classical / learned feature kernels."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

from .gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
from .features import Candidate
from typing import Sequence

KernelMode = Literal["spatial", "classical", "learned", "hybrid"]


@dataclass
class SurrogateConfig:
    mode: KernelMode = "classical"
    lengthscale_um: float = 1.5
    feature_lengthscale: float = 1.0
    beta: float = 1.5
    redundancy_um: float = 1.2
    noise_variance: float = 0.05
    seed: int = 0
    # Fixed development-selected hyperparameters — do not optimize per test session
    frozen: bool = True


def build_surrogate(candidates: Sequence[Candidate], cfg: SurrogateConfig) -> AdaptiveGPPlanner:
    use_feat = cfg.mode in ("classical", "learned", "hybrid")
    if cfg.mode == "spatial":
        use_feat = False
    gp_cfg = AdaptiveGPConfig(
        lengthscale_um=cfg.lengthscale_um,
        feature_lengthscale=cfg.feature_lengthscale,
        beta=cfg.beta,
        redundancy_um=cfg.redundancy_um,
        noise_variance=cfg.noise_variance,
        seed=cfg.seed,
        use_feature_kernel=use_feat,
    )
    return AdaptiveGPPlanner(candidates, gp_cfg)
