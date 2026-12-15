"""Uncertainty-guided sequential measurement planning (exploratory extension).

Frozen Challenge 1.22 static planners remain authoritative for the primary submission.
This package never retunes frozen targets or evaluation artifacts.
"""

from .gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
from .replay import AdaptiveInvestigation, InvestigationStep
from .session import MicroAdaptiveSession
from .surrogate import SurrogateConfig
from .synthetic_benchmark import SyntheticWorld, run_synthetic_comparison

__all__ = [
    "AdaptiveGPConfig",
    "AdaptiveGPPlanner",
    "AdaptiveInvestigation",
    "InvestigationStep",
    "MicroAdaptiveSession",
    "SurrogateConfig",
    "SyntheticWorld",
    "run_synthetic_comparison",
]
