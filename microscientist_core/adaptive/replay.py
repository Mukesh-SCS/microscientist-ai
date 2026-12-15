"""Sequential adaptive investigation with server-side lock/reveal discipline."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from microscientist_core.coordinates import GridSpec, map_survey_pick_to_native_afm

from .features import Candidate, generate_candidates, local_afm_relief, local_afm_relief_native_window
from .gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner


@dataclass
class InvestigationStep:
    step: int
    proposed: Dict[str, Any]
    locked: bool
    revealed: bool
    observable: bool
    relief: Optional[float]
    support_frac: Optional[float]
    cumulative_observable: int
    notes: str = ""


@dataclass
class AdaptiveInvestigation:
    """In-memory sequential replay. Hidden AFM never exposed until lock+reveal."""

    field_id: str
    se: np.ndarray
    afm: np.ndarray
    pitch_y_um: float
    pitch_x_um: float
    side: int = 32
    budget_k: int = 5
    gmag: Optional[np.ndarray] = None
    qsum: Optional[np.ndarray] = None
    origin_y_um: float = 0.0
    origin_x_um: float = 0.0
    stride: int = 8
    config: AdaptiveGPConfig = field(default_factory=AdaptiveGPConfig)
    label: str = "EXPLORATORY"
    mode: str = "offline_acquisition_replay"  # never live microscope
    # When set, observations use native AFM via stage transforms (no AFM resize).
    survey_grid: Optional[GridSpec] = None
    afm_native: Optional[np.ndarray] = None
    afm_grid: Optional[GridSpec] = None
    physical_window_um: Optional[float] = None

    def __post_init__(self) -> None:
        cands = generate_candidates(
            se=self.se,
            gmag=self.gmag,
            qsum=self.qsum,
            side=self.side,
            pitch_y_um=self.pitch_y_um,
            pitch_x_um=self.pitch_x_um,
            stride=self.stride,
            origin_y_um=self.origin_y_um,
            origin_x_um=self.origin_x_um,
            field_id=self.field_id,
        )
        if not cands:
            raise ValueError("No eligible candidates")
        self.planner = AdaptiveGPPlanner(cands, self.config)
        self.steps: List[InvestigationStep] = []
        self._pending: Optional[Dict[str, Any]] = None
        self._locked = False
        self._started = False
        self.seed = self.config.seed

    def start_investigation(self) -> Dict[str, Any]:
        self._started = True
        self._pending = None
        self._locked = False
        return {
            "status": "ok",
            "field_id": self.field_id,
            "n_candidates": len(self.planner.candidates),
            "budget_k": self.budget_k,
            "label": self.label,
            "mode": self.mode,
            "not_live_microscope": True,
            "seed": self.seed,
        }

    def propose_next_measurement(self) -> Dict[str, Any]:
        if not self._started:
            return {"status": "error", "reason": "call start_investigation first"}
        if len(self.steps) >= self.budget_k:
            return {"status": "budget_exhausted", "steps": len(self.steps)}
        if self._pending is not None and not self.steps:
            # allow re-propose before first lock
            pass
        if self._pending is not None and self._locked and not (self.steps and self.steps[-1].revealed):
            return {"status": "error", "reason": "reveal current locked measurement before proposing next"}
        prop = self.planner.propose_next()
        if prop is None:
            return {"status": "no_candidates"}
        self._pending = prop
        self._locked = False
        return {"status": "ok", "proposal": prop, "step": len(self.steps) + 1}

    def inspect_prediction(self) -> Dict[str, Any]:
        maps = self.planner.prediction_maps_on_candidates()
        return {"status": "ok", "n": len(maps["candidates"]), "sample": maps["candidates"][:50]}

    def inspect_uncertainty(self) -> Dict[str, Any]:
        maps = self.planner.prediction_maps_on_candidates()
        stds = [c["std"] for c in maps["candidates"]]
        return {
            "status": "ok",
            "mean_std": float(np.mean(stds)) if stds else None,
            "max_std": float(np.max(stds)) if stds else None,
            "sample": sorted(maps["candidates"], key=lambda r: -r["std"])[:20],
        }

    def lock_measurement(self) -> Dict[str, Any]:
        if self._pending is None:
            return {"status": "error", "reason": "no pending proposal"}
        self._locked = True
        return {
            "status": "ok",
            "locked": True,
            "cand_id": self._pending["cand_id"],
            "window": {k: self._pending[k] for k in ("r0", "c0", "r1", "c1", "cy", "cx")},
            "note": "AFM still hidden until reveal_recorded_observation",
        }

    def reveal_recorded_observation(self) -> Dict[str, Any]:
        if not self._locked or self._pending is None:
            return {"status": "WITHHELD", "reason": "server requires lock_measurement first"}
        prop = self._pending
        native_map = None
        if self.survey_grid is not None and self.afm_native is not None and self.afm_grid is not None:
            native_map = map_survey_pick_to_native_afm(
                cy=int(prop["cy"]),
                cx=int(prop["cx"]),
                side_px=self.side,
                survey_grid=self.survey_grid,
                afm_grid=self.afm_grid,
                physical_side_um=self.physical_window_um,
            )
            if not native_map.get("observable") or native_map.get("r0") is None:
                stats = {
                    "observable": 0.0,
                    "relief": float("nan"),
                    "support_frac": float(native_map.get("support_frac") or 0.0),
                }
            else:
                stats = local_afm_relief_native_window(
                    self.afm_native,
                    r0=int(native_map["r0"]),
                    c0=int(native_map["c0"]),
                    r1=int(native_map["r1"]),
                    c1=int(native_map["c1"]),
                    pitch_y_um=float(self.afm_grid.pitch_y_um),
                    pitch_x_um=float(self.afm_grid.pitch_x_um),
                )
        else:
            stats = local_afm_relief(
                self.afm,
                cy=int(prop["cy"]),
                cx=int(prop["cx"]),
                side=self.side,
                pitch_y_um=self.pitch_y_um,
                pitch_x_um=self.pitch_x_um,
            )
        observable = bool(stats["observable"])
        relief = stats["relief"] if observable else float("nan")
        self.planner.observe(prop["cand_id"], float(relief) if observable else float("nan"), observable=observable)
        notes = "unobservable — budget consumed" if not observable else "local AFM relief revealed"
        if native_map is not None:
            notes = f"{notes}; native_stage_map={native_map.get('reason')}"
        step = InvestigationStep(
            step=len(self.steps) + 1,
            proposed=dict(prop),
            locked=True,
            revealed=True,
            observable=observable,
            relief=None if not observable else float(relief),
            support_frac=float(stats["support_frac"]),
            cumulative_observable=sum(1 for s in self.steps if s.observable) + int(observable),
            notes=notes,
        )
        self.steps.append(step)
        self._pending = None
        self._locked = False
        return {
            "status": "ok",
            "observable": observable,
            "relief": step.relief,
            "support_frac": step.support_frac,
            "cand_id": prop["cand_id"],
            "budget_used": len(self.steps),
            "budget_k": self.budget_k,
            "native_afm_window": None
            if native_map is None
            else {k: native_map.get(k) for k in ("r0", "c0", "r1", "c1", "cy", "cx", "reason", "support_frac")},
            # Never return raw AFM array
            "image_bytes_returned": False,
        }

    def update_scientific_model(self) -> Dict[str, Any]:
        pred = self.planner.predict()
        return {
            "status": "ok",
            "n_observations": len(self.planner.observed_ids),
            "n_unobservable": len(self.planner.unobservable_ids),
            "pred_mean_range": [float(np.min(pred["mean"])), float(np.max(pred["mean"]))],
            "pred_std_range": [float(np.min(pred["std"])), float(np.max(pred["std"]))],
        }

    def summarize_investigation(self) -> Dict[str, Any]:
        return {
            "status": "ok",
            "field_id": self.field_id,
            "label": self.label,
            "mode": self.mode,
            "not_live_microscope": True,
            "budget_k": self.budget_k,
            "steps": [asdict(s) for s in self.steps],
            "observed_ids": list(self.planner.observed_ids),
            "unobservable_ids": list(self.planner.unobservable_ids),
        }

    def run_automatic(self) -> Dict[str, Any]:
        """Deterministic full budget loop for offline benchmarks."""
        self.start_investigation()
        t0 = time.time()
        while len(self.steps) < self.budget_k:
            p = self.propose_next_measurement()
            if p.get("status") != "ok":
                break
            self.lock_measurement()
            self.reveal_recorded_observation()
            self.update_scientific_model()
        out = self.summarize_investigation()
        out["runtime_s"] = round(time.time() - t0, 4)
        return out

    def save_log(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.summarize_investigation(), indent=2))
