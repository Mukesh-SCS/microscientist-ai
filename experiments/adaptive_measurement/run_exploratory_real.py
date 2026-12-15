#!/usr/bin/env python3
"""Exploratory adaptive GP on mounted FusionScope fields (NOT independent validation).

Uses previously studied specimens — results are EXPLORATORY and must not be claimed
as independent confirmation of method superiority.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
from microscientist_core.adaptive.replay import AdaptiveInvestigation
from microscientist_core.adaptive.synthetic_benchmark import (
    coverage_top_decile,
    cumulative_local_relief,
    select_by_score,
    select_random,
    _windows_from_picks,
)
from microscientist_core.quadrants import quadrant_maps
from microscientist_core.scoring import prepare_afm_coverage_context

OUT = ROOT / "experiments" / "adaptive_measurement" / "exploratory_real"


def _load_field(name: str):
    from microscientist_core.fields import brass_survey, polymer_fine_survey, wire_60_survey, afm_path
    from microscientist_core.loader import load_channel

    if name == "brass_eval":
        sf = brass_survey("evaluation")
        side = 50
    elif name == "polymer_fine":
        sf = polymer_fine_survey()
        side = 50
    elif name == "wire_60um":
        sf = wire_60_survey()
        side = 200
    else:
        raise KeyError(name)
    afm = load_channel(afm_path(name), "held_out_afm")
    gmag = qsum = None
    if sf.quadrants is not None:
        q = quadrant_maps(sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"])
        gmag, qsum = q["gmag"], q["qsum"].astype(float)
    return sf, afm, gmag, qsum, side


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    fields = []
    for name in ("brass_eval", "polymer_fine", "wire_60um"):
        try:
            fields.append((name, _load_field(name)))
        except Exception as exc:  # noqa: BLE001
            (OUT / f"skip_{name}.txt").write_text(f"{type(exc).__name__}: {exc}")
    if not fields:
        (OUT / "status.json").write_text(json.dumps({"status": "NO_REAL_DATA", "label": "EXPLORATORY"}))
        print("No real fields mounted")
        return 0

    for name, (sf, afm, gmag, qsum, side) in fields:
        # Downsample survey for tractable candidate counts
        se = sf.se.astype(float)
        step = max(1, se.shape[0] // 256)
        se_s = se[::step, ::step]
        gmag_s = None if gmag is None else gmag[::step, ::step]
        qsum_s = None if qsum is None else qsum[::step, ::step]
        # Map AFM onto survey-sized grid via simple resize for local relief learning only
        from scipy import ndimage as ndi

        afm_s = ndi.zoom(afm.array, (se_s.shape[0] / afm.array.shape[0], se_s.shape[1] / afm.array.shape[1]), order=1)
        side_s = max(8, side // step)
        pitch = float(sf.se_grid.pitch_x_um) * step
        cands = generate_candidates(
            se=se_s, gmag=gmag_s, qsum=qsum_s, side=side_s, pitch_y_um=pitch, pitch_x_um=pitch, stride=max(4, side_s // 2), field_id=name
        )
        budget = 5
        methods = {
            "random": select_random(cands, budget, seed=11, redundancy_um=pitch * side_s),
            "se_intensity": select_by_score(cands, budget, pitch * side_s, lambda c: c.features[0]),
        }
        if gmag_s is not None:
            methods["bsd_magnitude"] = select_by_score(cands, budget, pitch * side_s, lambda c: c.features[3])
            methods["equal_weight_fusion"] = select_by_score(
                cands, budget, pitch * side_s, lambda c: 0.5 * c.features[0] + 0.5 * c.features[3]
            )
        gp = AdaptiveGPPlanner(cands, AdaptiveGPConfig(seed=11, lengthscale_um=pitch * side_s, redundancy_um=pitch * side_s * 0.8))
        methods["static_gp"] = gp.static_topk(budget)
        inv = AdaptiveInvestigation(
            field_id=name,
            se=se_s,
            afm=afm_s,
            gmag=gmag_s,
            qsum=qsum_s,
            pitch_y_um=pitch,
            pitch_x_um=pitch,
            side=side_s,
            budget_k=budget,
            stride=max(4, side_s // 2),
            config=AdaptiveGPConfig(seed=11, lengthscale_um=pitch * side_s, redundancy_um=pitch * side_s * 0.8),
            label="EXPLORATORY_REAL",
        )
        t0 = time.time()
        summary = inv.run_automatic()
        methods["adaptive_gp"] = [{"cy": s["proposed"]["cy"], "cx": s["proposed"]["cx"]} for s in summary["steps"]]
        rt = time.time() - t0
        inv.save_log(OUT / f"{name}_adaptive_log.json")

        for mname, picks in methods.items():
            wins = _windows_from_picks(picks, side_s)
            cov = coverage_top_decile(wins, afm_s, pitch)
            cum = cumulative_local_relief(wins, afm_s, side_s, pitch)
            rows.append(
                {
                    "field": name,
                    "method": mname,
                    "K": budget,
                    "coverage": cov["coverage"],
                    "cumulative_local_relief": cum[-1] if cum else float("nan"),
                    "n_unobservable": sum(1 for s in summary["steps"] if not s["observable"]) if mname == "adaptive_gp" else "",
                    "runtime_s": rt if mname == "adaptive_gp" else "",
                    "label": "EXPLORATORY_REAL",
                    "note": "Not independent validation — previously revealed specimen",
                }
            )

    path = OUT / "exploratory_comparison.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    meta = {
        "label": "EXPLORATORY_REAL",
        "independent_validation": False,
        "registration": "LIMITED",
        "fields": [n for n, _ in fields],
        "artifact": str(path.relative_to(ROOT)),
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
