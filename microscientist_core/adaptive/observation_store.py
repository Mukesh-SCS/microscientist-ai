"""Server-side observation service — local AFM relief only after lock.

Never exposes full AFM arrays, top-decile thresholds, or unrequested regions.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional

import numpy as np

from .features import local_afm_relief


@dataclass
class ObservationRecord:
    step: int
    cand_id: str
    window_hash: str
    locked: bool
    revealed: bool
    observable: bool
    relief: Optional[float]
    support_frac: Optional[float]
    notes: str = ""


@dataclass
class ObservationStore:
    afm: np.ndarray
    side: int
    pitch_y_um: float
    pitch_x_um: float
    records: List[ObservationRecord] = field(default_factory=list)
    _locked: Optional[dict] = None

    def window_hash(self, window: dict) -> str:
        blob = json.dumps({k: window[k] for k in ("r0", "c0", "r1", "c1", "cy", "cx") if k in window}, sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()[:16]

    def lock(self, proposal: dict) -> dict:
        wh = self.window_hash(proposal)
        self._locked = {"proposal": dict(proposal), "window_hash": wh}
        return {"status": "ok", "locked": True, "cand_id": proposal["cand_id"], "window_hash": wh}

    def reveal(self) -> dict:
        if not self._locked:
            return {"status": "WITHHELD", "reason": "lock required before reveal"}
        prop = self._locked["proposal"]
        stats = local_afm_relief(
            self.afm,
            cy=int(prop["cy"]),
            cx=int(prop["cx"]),
            side=self.side,
            pitch_y_um=self.pitch_y_um,
            pitch_x_um=self.pitch_x_um,
        )
        observable = bool(stats["observable"])
        # Do NOT encode unobservable as zero relief
        relief = float(stats["relief"]) if observable else None
        rec = ObservationRecord(
            step=len(self.records) + 1,
            cand_id=str(prop["cand_id"]),
            window_hash=self._locked["window_hash"],
            locked=True,
            revealed=True,
            observable=observable,
            relief=relief,
            support_frac=float(stats["support_frac"]),
            notes="unobservable — budget consumed" if not observable else "local AFM relief",
        )
        self.records.append(rec)
        self._locked = None
        return {
            "status": "ok",
            "observable": observable,
            "relief": relief,
            "support_frac": rec.support_frac,
            "cand_id": rec.cand_id,
            "window_hash": rec.window_hash,
            "image_bytes_returned": False,
            "budget_consumed": True,
        }

    def audit_log(self) -> List[dict]:
        return [asdict(r) for r in self.records]
