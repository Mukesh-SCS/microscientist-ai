"""Sequential adaptive investigation session with audit logging."""
from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

from .acquisition import abstain_if_flat, propose_ucb, static_rank_after_init
from .features import Candidate, generate_candidates, local_afm_relief
from .gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
from .observation_store import ObservationStore
from .surrogate import SurrogateConfig, build_surrogate


@dataclass
class MicroAdaptiveSession:
    """Strict lock→reveal→update loop. Offline acquisition replay only."""

    field_id: str
    se: np.ndarray
    afm: np.ndarray
    pitch_y_um: float
    pitch_x_um: float
    candidates: List[Candidate]
    side: int = 32
    budget_k: int = 5
    surrogate_cfg: SurrogateConfig = field(default_factory=SurrogateConfig)
    label: str = "EXPLORATORY"
    mode: str = "offline_acquisition_replay"
    config_hash: str = ""

    def __post_init__(self) -> None:
        self.planner = build_surrogate(self.candidates, self.surrogate_cfg)
        self.store = ObservationStore(
            afm=self.afm, side=self.side, pitch_y_um=self.pitch_y_um, pitch_x_um=self.pitch_x_um
        )
        self._pending: Optional[dict] = None
        self._started = False
        self._static_queue: List[dict] = []
        self.static_mode = False
        if not self.config_hash:
            blob = json.dumps(
                {"field": self.field_id, "budget": self.budget_k, "surr": asdict(self.surrogate_cfg), "n_cand": len(self.candidates)},
                sort_keys=True,
                default=str,
            )
            self.config_hash = hashlib.sha256(blob.encode()).hexdigest()[:16]

    def start_investigation(self) -> dict:
        self._started = True
        self._pending = None
        return {
            "status": "ok",
            "field_id": self.field_id,
            "n_candidates": len(self.candidates),
            "budget_k": self.budget_k,
            "label": self.label,
            "mode": self.mode,
            "not_live_microscope": True,
            "config_hash": self.config_hash,
            "surrogate_mode": self.surrogate_cfg.mode,
        }

    def inspect_available_evidence(self) -> dict:
        return {
            "status": "ok",
            "n_candidates": len(self.candidates),
            "n_observed": len(self.planner.observed_ids),
            "n_unobservable": len(self.planner.unobservable_ids),
            "budget_remaining": self.budget_k - len(self.store.records),
            "channels": "survey SE/BSD features only until reveal",
        }

    def propose_next_measurement(self) -> dict:
        if not self._started:
            return {"status": "error", "reason": "start_investigation first"}
        if len(self.store.records) >= self.budget_k:
            return {"status": "budget_exhausted"}
        if abstain_if_flat(self.planner) and len(self.store.records) > 0:
            return {"status": "abstain", "reason": "degenerate posterior"}
        if self.static_mode and self._static_queue:
            prop = self._static_queue.pop(0)
        else:
            prop = propose_ucb(self.planner)
        if prop is None:
            return {"status": "no_candidates"}
        self._pending = prop
        return {"status": "ok", "proposal": prop, "step": len(self.store.records) + 1}

    def inspect_prediction(self) -> dict:
        maps = self.planner.prediction_maps_on_candidates()
        return {"status": "ok", "n": len(maps["candidates"]), "sample": maps["candidates"][:50]}

    def inspect_uncertainty(self) -> dict:
        maps = self.planner.prediction_maps_on_candidates()
        stds = [c["std"] for c in maps["candidates"]]
        return {
            "status": "ok",
            "mean_std": float(np.mean(stds)) if stds else None,
            "max_std": float(np.max(stds)) if stds else None,
            "note": "GP predictive std is not calibrated physical measurement uncertainty",
            "sample": sorted(maps["candidates"], key=lambda r: -r["std"])[:20],
        }

    def lock_measurement(self) -> dict:
        if self._pending is None:
            return {"status": "error", "reason": "no pending proposal"}
        return self.store.lock(self._pending)

    def reveal_recorded_observation(self) -> dict:
        out = self.store.reveal()
        if out.get("status") != "ok":
            return out
        # Update surrogate: missing obs consume budget but are NOT encoded as zero relief
        if out["observable"] and out["relief"] is not None:
            self.planner.observe(out["cand_id"], float(out["relief"]), observable=True)
        else:
            self.planner.observe(out["cand_id"], float("nan"), observable=False)
        self._pending = None
        out["budget_used"] = len(self.store.records)
        out["budget_k"] = self.budget_k
        return out

    def update_scientific_model(self) -> dict:
        pred = self.planner.predict()
        return {
            "status": "ok",
            "n_observations": len(self.planner.observed_ids),
            "n_unobservable": len(self.planner.unobservable_ids),
            "pred_mean_range": [float(np.min(pred["mean"])), float(np.max(pred["mean"]))],
            "pred_std_range": [float(np.min(pred["std"])), float(np.max(pred["std"]))],
            "config_hash": self.config_hash,
        }

    def summarize_investigation(self) -> dict:
        return {
            "status": "ok",
            "field_id": self.field_id,
            "label": self.label,
            "mode": self.mode,
            "not_live_microscope": True,
            "config_hash": self.config_hash,
            "surrogate_mode": self.surrogate_cfg.mode,
            "steps": self.store.audit_log(),
            "observed_ids": list(self.planner.observed_ids),
            "unobservable_ids": list(self.planner.unobservable_ids),
        }

    def enable_static_after_init(self, remaining_k: int) -> None:
        """After shared initial observation, freeze ranking for static arm."""
        self.static_mode = True
        self._static_queue = static_rank_after_init(self.planner, remaining_k)

    def run_automatic(self, *, shared_init: bool = False, static: bool = False) -> dict:
        self.start_investigation()
        t0 = time.time()
        while len(self.store.records) < self.budget_k:
            if shared_init and len(self.store.records) == 1 and static:
                self.enable_static_after_init(self.budget_k - 1)
            p = self.propose_next_measurement()
            if p.get("status") != "ok":
                break
            self.lock_measurement()
            self.reveal_recorded_observation()
            self.update_scientific_model()
        out = self.summarize_investigation()
        out["runtime_s"] = round(time.time() - t0, 4)
        return out

    def save_audit(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summarize_investigation(), indent=2))
