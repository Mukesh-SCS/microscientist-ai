#!/usr/bin/env python3
"""Lightweight linear probe on synthetic survey features → local AFM relief.

Not deep learning. Documents that classical features already carry signal on the
synthetic simulator; does not justify unverified real-data supervision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.features import generate_candidates, local_afm_relief
from microscientist_core.adaptive.synthetic_benchmark import SyntheticWorld

OUT = Path(__file__).resolve().parent


def main() -> int:
    # Independent seeds: train 1..5, test 101..105
    Xtr, ytr = [], []
    for seed in range(1, 6):
        w = SyntheticWorld(seed=seed).generate()
        cands = generate_candidates(se=w["se"], gmag=w["gmag"], qsum=w["qsum"], side=24, pitch_y_um=0.05, pitch_x_um=0.05, stride=10, field_id=f"tr{seed}")
        for c in cands[::3]:
            st = local_afm_relief(w["afm"], cy=c.cy, cx=c.cx, side=24, pitch_y_um=0.05, pitch_x_um=0.05)
            if st["observable"]:
                Xtr.append(c.features)
                ytr.append(st["relief"])
    Xtr = np.asarray(Xtr)
    ytr = np.asarray(ytr)
    # Ridge closed form
    X = np.hstack([Xtr, np.ones((len(Xtr), 1))])
    lam = 1e-2
    wgt = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ ytr)

    Xte, yte = [], []
    for seed in (101, 102, 103, 104, 105):
        w = SyntheticWorld(seed=seed).generate()
        cands = generate_candidates(se=w["se"], gmag=w["gmag"], qsum=w["qsum"], side=24, pitch_y_um=0.05, pitch_x_um=0.05, stride=10, field_id=f"te{seed}")
        for c in cands[::3]:
            st = local_afm_relief(w["afm"], cy=c.cy, cx=c.cx, side=24, pitch_y_um=0.05, pitch_x_um=0.05)
            if st["observable"]:
                Xte.append(c.features)
                yte.append(st["relief"])
    Xte = np.asarray(Xte)
    yte = np.asarray(yte)
    pred = np.hstack([Xte, np.ones((len(Xte), 1))]) @ wgt
    rmse = float(np.sqrt(np.mean((pred - yte) ** 2)))
    corr = float(np.corrcoef(pred, yte)[0, 1]) if len(yte) > 2 else float("nan")
    out = {
        "model": "ridge_linear_probe",
        "n_train": int(len(ytr)),
        "n_test": int(len(yte)),
        "rmse": rmse,
        "corr": corr,
        "param_count": int(wgt.size),
        "gpu": False,
        "note": "Synthetic only — classical features; deep models stopped (see STATUS.json)",
    }
    (OUT / "linear_probe_synthetic.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
