#!/usr/bin/env python3
"""Factorial synthetic comparison: classical/learned × static/adaptive (+ baselines).

Uses frozen protocol from representation_learning/microencoder/protocol when present,
else freezes a local copy. Shared initial observation for static vs adaptive GP.
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.candidates import attach_embeddings, spatial_only_features
from microscientist_core.adaptive.evaluation import auc_coverage, coverage_top_decile, paired_bootstrap_ci
from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_benchmark import select_by_score, select_random, _windows_from_picks
from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen, freeze_protocol, load_protocol

OUT = ROOT / "experiments" / "adaptive_measurement" / "factorial"
PROTO_CANDIDATES = [
    ROOT / "experiments" / "representation_learning" / "microencoder" / "protocol" / "protocol_freeze.json",
    OUT / "protocol_freeze.json",
]


def _load_encoder(device: str = "cpu"):
    try:
        import torch
        from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint
    except Exception:
        return None
    ckpt = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
    if not ckpt.is_file():
        return None
    loaded = load_encoder_checkpoint(ckpt, device=device)
    stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
    return EmbeddingExtractor(loaded["model"], stats=stats, device=device)


def _stack_from_maps(maps: dict) -> dict:
    st = {"se": maps["se"].astype(np.float32)}
    if maps.get("ne") is not None:
        st["bsd_ne"] = maps["ne"].astype(np.float32)
        st["bsd_nw"] = maps["nw"].astype(np.float32)
        st["bsd_se"] = maps["seq"].astype(np.float32)
        st["bsd_sw"] = maps["sw"].astype(np.float32)
    return st


def run_session(cands, maps, side, pitch, budget, surr: SurrogateConfig, *, static: bool, shared_init: bool) -> dict:
    sess = MicroAdaptiveSession(
        field_id=f"s{maps['seed']}",
        se=maps["se"],
        afm=maps["afm"],
        pitch_y_um=pitch,
        pitch_x_um=pitch,
        candidates=list(cands),
        side=side,
        budget_k=budget,
        surrogate_cfg=surr,
        label="SYNTHETIC_FACTORIAL",
    )
    return sess.run_automatic(shared_init=shared_init, static=static)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proto_path = next((p for p in PROTO_CANDIDATES if p.is_file()), None)
    if proto_path is None:
        proto = freeze_protocol(OUT, n_dev=30, n_test=40)  # capped for runtime; full 100 optional
    else:
        proto = load_protocol(proto_path)
    # Use up to 40 test specimens for feasibility (document if capped)
    test_specs = proto["test"][:40]
    side, budget, pitch = 24, 5, 0.05
    extractor = _load_encoder("cpu")
    rows = []
    by_method_delta: Dict[str, List[float]] = {}

    for spec in test_specs:
        maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="test").generate()
        cands = generate_candidates(
            se=maps["se"],
            gmag=maps.get("gmag"),
            qsum=maps.get("qsum"),
            side=side,
            pitch_y_um=pitch,
            pitch_x_um=pitch,
            stride=8,
            field_id=f"t{spec['seed']}",
        )
        if not cands:
            continue
        methods = {}
        methods["random"] = select_random(cands, budget, seed=spec["seed"] + 3, redundancy_um=1.2)
        methods["se_intensity"] = select_by_score(cands, budget, 1.2, lambda c: c.features[0])
        if maps.get("gmag") is not None:
            methods["bsd_magnitude"] = select_by_score(cands, budget, 1.2, lambda c: c.features[3])
            methods["equal_weight_fusion"] = select_by_score(
                cands, budget, 1.2, lambda c: 0.5 * c.features[0] + 0.5 * c.features[3]
            )
        def picks_from_summary(summary, cand_list=cands):
            out = []
            by_id = {c.cand_id: c for c in cand_list}
            for s in summary["steps"]:
                c = by_id.get(s["cand_id"])
                if c:
                    out.append({"cy": c.cy, "cx": c.cx, "cand_id": c.cand_id})
            return out

        # A: classical + static (shared init obs, then freeze ranking)
        surr_c = SurrogateConfig(mode="classical", seed=spec["seed"])
        sum_a = run_session(cands, maps, side, pitch, budget, surr_c, static=True, shared_init=True)
        methods["A_classical_static"] = picks_from_summary(sum_a)
        # B: classical + adaptive
        sum_b = run_session(cands, maps, side, pitch, budget, surr_c, static=False, shared_init=True)
        methods["B_classical_adaptive"] = picks_from_summary(sum_b)

        # Spatial-only GP adaptive
        spat = spatial_only_features(cands)
        surr_s = SurrogateConfig(mode="spatial", seed=spec["seed"], lengthscale_um=1.5)
        sum_s = run_session(spat, maps, side, pitch, budget, surr_s, static=False, shared_init=False)
        methods["spatial_only_adaptive"] = picks_from_summary(sum_s)

        if extractor is not None:
            centers = [(c.cy, c.cx) for c in cands]
            emb = extractor.embed_candidates(_stack_from_maps(maps), centers, patch_px=min(64, side * 2))
            # Learned features only (replace classical)
            learned = []
            for c, e in zip(cands, emb):
                from microscientist_core.adaptive.features import Candidate

                learned.append(
                    Candidate(
                        cand_id=c.cand_id,
                        cy=c.cy,
                        cx=c.cx,
                        r0=c.r0,
                        c0=c.c0,
                        r1=c.r1,
                        c1=c.c1,
                        y_um=c.y_um,
                        x_um=c.x_um,
                        features=np.asarray(e, dtype=float),
                        prior_score=float(np.mean(e)),
                    )
                )
            hybrid = attach_embeddings(cands, emb)
            surr_l = SurrogateConfig(mode="learned", seed=spec["seed"])
            sum_c = run_session(learned, maps, side, pitch, budget, surr_l, static=True, shared_init=True)
            methods["C_learned_static"] = picks_from_summary(sum_c)
            sum_d = run_session(learned, maps, side, pitch, budget, surr_l, static=False, shared_init=True)
            methods["D_learned_adaptive"] = picks_from_summary(sum_d)
            surr_h = SurrogateConfig(mode="hybrid", seed=spec["seed"])
            sum_h = run_session(hybrid, maps, side, pitch, budget, surr_h, static=False, shared_init=True)
            methods["hybrid_classical_learned_adaptive"] = picks_from_summary(sum_h)

        for name, picks in methods.items():
            wins = _windows_from_picks(picks, side)
            covs = []
            for k in range(1, len(wins) + 1):
                cov_k = coverage_top_decile(wins[:k], maps["afm"], pitch)
                covs.append(cov_k["coverage"])
                rows.append(
                    {
                        "seed": spec["seed"],
                        "scenario": spec["scenario"],
                        "method": name,
                        "K": k,
                        "coverage": cov_k["coverage"],
                        "n_proxy": cov_k["n_proxy"],
                        "label": "SYNTHETIC_FACTORIAL",
                    }
                )
            if covs:
                rows.append(
                    {
                        "seed": spec["seed"],
                        "scenario": spec["scenario"],
                        "method": name,
                        "K": "AUC",
                        "coverage": auc_coverage(covs),
                        "n_proxy": "",
                        "label": "SYNTHETIC_FACTORIAL",
                    }
                )

        # Paired delta adaptive - static classical
        if "A_classical_static" in methods and "B_classical_adaptive" in methods:
            ca = coverage_top_decile(_windows_from_picks(methods["A_classical_static"], side), maps["afm"], pitch)["coverage"]
            cb = coverage_top_decile(_windows_from_picks(methods["B_classical_adaptive"], side), maps["afm"], pitch)["coverage"]
            by_method_delta.setdefault("B_minus_A", []).append(cb - ca)

    path = OUT / "factorial_comparison.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Aggregate K=5
    agg = []
    methods = sorted({r["method"] for r in rows if r["K"] == 5})
    for m in methods:
        vals = [float(r["coverage"]) for r in rows if r["method"] == m and r["K"] == 5 and np.isfinite(r["coverage"])]
        agg.append(
            {
                "method": m,
                "mean": float(np.mean(vals)),
                "median": float(np.median(vals)),
                "std": float(np.std(vals)),
                "n": len(vals),
            }
        )
    with (OUT / "factorial_aggregate_K5.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(agg[0].keys()))
        w.writeheader()
        w.writerows(agg)

    boot = {k: paired_bootstrap_ci(v) for k, v in by_method_delta.items()}
    meta = {
        "n_test_used": len(test_specs),
        "n_test_protocol": len(proto["test"]),
        "encoder_loaded": extractor is not None,
        "bootstrap_B_minus_A": boot.get("B_minus_A"),
        "aggregate": agg,
        "note": "Synthetic factorial; not real-instrument performance. Learned arms skipped if no checkpoint.",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
