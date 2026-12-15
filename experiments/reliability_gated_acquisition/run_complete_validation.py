#!/usr/bin/env python3
"""Complete residual-GP validation on independent seeds with prior-only static arm.

Eligible-specimen BSD comparisons. Does not overwrite prior independent_eval/.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.reliability_gated_acquisition.method_v1 import ReliabilityGateConfig, classical_prior, run_residual_budget
from microscientist_core.adaptive.evaluation import auc_coverage, coverage_top_decile, paired_bootstrap_ci
from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_benchmark import select_by_score, _windows_from_picks
from microscientist_core.adaptive.synthetic_world_v2 import SCENARIOS, SyntheticSpecimen

OUT = ROOT / "experiments" / "reliability_gated_acquisition" / "complete_validation"
GATE = ROOT / "experiments" / "reliability_gated_acquisition" / "gate_freeze_v1.json"
CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
SIDE, BUDGET, PITCH = 24, 5, 0.05
# Reuse independent seed block for paired continuity + report prior-only
SEEDS = list(range(2000, 2040))


def prior_only_static(cands, k: int, redundancy_um: float):
    """Static ranking by classical prior score only (no GP updates)."""
    order = sorted(cands, key=lambda c: -classical_prior(c))
    picks, xy = [], []
    for c in order:
        if any(np.hypot(c.y_um - y, c.x_um - x) < redundancy_um for y, x in xy):
            continue
        picks.append({"cy": c.cy, "cx": c.cx, "cand_id": c.cand_id})
        xy.append((c.y_um, c.x_um))
        if len(picks) >= k:
            break
    return picks


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    gate = ReliabilityGateConfig(**json.loads(GATE.read_text()))
    extractor = None
    if gate.go and gate.learned_weight > 0:
        from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint
        loaded = load_encoder_checkpoint(CKPT, device="cpu")
        stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
        extractor = EmbeddingExtractor(loaded["model"], stats=stats, device="cpu")

    rows = []
    paired = {k: [] for k in (
        "residual_gated_minus_B", "residual_classical_minus_B", "gated_minus_classical_residual",
        "residual_gated_minus_bsd", "residual_gated_minus_prior_static", "B_minus_prior_static",
    )}

    for i, seed in enumerate(SEEDS):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        maps = SyntheticSpecimen(seed=seed, scenario=scenario, split="test").generate()
        has_bsd = maps.get("gmag") is not None
        cands = generate_candidates(
            se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
            side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=8, field_id=f"cv{seed}",
        )
        if not cands:
            continue
        emb = None
        if extractor is not None:
            st = {"se": maps["se"].astype(np.float32)}
            if maps.get("ne") is not None:
                st.update({
                    "bsd_ne": maps["ne"].astype(np.float32), "bsd_nw": maps["nw"].astype(np.float32),
                    "bsd_se": maps["seq"].astype(np.float32), "bsd_sw": maps["sw"].astype(np.float32),
                })
            emb = extractor.embed_candidates(st, [(c.cy, c.cx) for c in cands], patch_px=64)

        methods = {}
        methods["prior_only_static"] = prior_only_static(cands, BUDGET, 1.2)
        if has_bsd:
            methods["bsd_magnitude"] = select_by_score(cands, BUDGET, 1.2, lambda c: c.features[3])

        by = {c.cand_id: c for c in cands}
        for label, static in (("A_classical_static", True), ("B_classical_adaptive", False)):
            sess = MicroAdaptiveSession(
                field_id=f"cv{seed}{label}", se=maps["se"], afm=maps["afm"],
                pitch_y_um=PITCH, pitch_x_um=PITCH, candidates=cands, side=SIDE, budget_k=BUDGET,
                surrogate_cfg=SurrogateConfig(mode="classical", seed=seed), label="COMPLETE_VAL",
            )
            sm = sess.run_automatic(shared_init=True, static=static)
            methods[label] = [{"cy": by[s["cand_id"]].cy, "cx": by[s["cand_id"]].cx} for s in sm["steps"] if s["cand_id"] in by]

        out_g = run_residual_budget(cands, maps["afm"], SIDE, PITCH, gate, budget_k=BUDGET, learned_feats=emb, static_after_init=False)
        methods["residual_reliability_gated"] = [{"cy": s["cy"], "cx": s["cx"]} for s in out_g["steps"]]
        gate_c = ReliabilityGateConfig(**{**gate.__dict__, "learned_weight": 0.0, "go": False})
        out_c = run_residual_budget(cands, maps["afm"], SIDE, PITCH, gate_c, budget_k=BUDGET, learned_feats=None, static_after_init=False)
        methods["residual_classical_kernel"] = [{"cy": s["cy"], "cx": s["cx"]} for s in out_c["steps"]]
        # Residual static after shared init
        out_rs = run_residual_budget(cands, maps["afm"], SIDE, PITCH, gate_c, budget_k=BUDGET, learned_feats=None, static_after_init=True)
        methods["residual_classical_static"] = [{"cy": s["cy"], "cx": s["cx"]} for s in out_rs["steps"]]

        covs_k5 = {}
        for name, picks in methods.items():
            wins = _windows_from_picks(picks, SIDE)
            curve = []
            for k in range(1, len(wins) + 1):
                ck = coverage_top_decile(wins[:k], maps["afm"], PITCH)
                curve.append(ck["coverage"])
                rows.append({
                    "seed": seed, "scenario": scenario, "method": name, "K": k,
                    "coverage": ck["coverage"], "has_bsd": int(has_bsd),
                    "label": "RESIDUAL_COMPLETE_VALIDATION",
                })
            if curve:
                rows.append({
                    "seed": seed, "scenario": scenario, "method": name, "K": "AUC",
                    "coverage": auc_coverage(curve), "has_bsd": int(has_bsd),
                    "label": "RESIDUAL_COMPLETE_VALIDATION",
                })
                covs_k5[name] = curve[-1]

        if "residual_reliability_gated" in covs_k5 and "B_classical_adaptive" in covs_k5:
            paired["residual_gated_minus_B"].append(covs_k5["residual_reliability_gated"] - covs_k5["B_classical_adaptive"])
        if "residual_classical_kernel" in covs_k5 and "B_classical_adaptive" in covs_k5:
            paired["residual_classical_minus_B"].append(covs_k5["residual_classical_kernel"] - covs_k5["B_classical_adaptive"])
        if "residual_reliability_gated" in covs_k5 and "residual_classical_kernel" in covs_k5:
            paired["gated_minus_classical_residual"].append(covs_k5["residual_reliability_gated"] - covs_k5["residual_classical_kernel"])
        if has_bsd and "residual_reliability_gated" in covs_k5 and "bsd_magnitude" in covs_k5:
            paired["residual_gated_minus_bsd"].append(covs_k5["residual_reliability_gated"] - covs_k5["bsd_magnitude"])
        if "residual_reliability_gated" in covs_k5 and "prior_only_static" in covs_k5:
            paired["residual_gated_minus_prior_static"].append(covs_k5["residual_reliability_gated"] - covs_k5["prior_only_static"])
        if "B_classical_adaptive" in covs_k5 and "prior_only_static" in covs_k5:
            paired["B_minus_prior_static"].append(covs_k5["B_classical_adaptive"] - covs_k5["prior_only_static"])

    with (OUT / "comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = []
    for m in sorted({r["method"] for r in rows if r["K"] == 5}):
        vals = [float(r["coverage"]) for r in rows if r["method"] == m and r["K"] == 5]
        # complete-modality subset
        vals_bsd = [float(r["coverage"]) for r in rows if r["method"] == m and r["K"] == 5 and int(r["has_bsd"]) == 1]
        vals_miss = [float(r["coverage"]) for r in rows if r["method"] == m and r["K"] == 5 and int(r["has_bsd"]) == 0]
        agg.append({
            "method": m,
            "mean_all": float(np.mean(vals)), "n_all": len(vals),
            "mean_complete_modality": float(np.mean(vals_bsd)) if vals_bsd else float("nan"),
            "n_complete": len(vals_bsd),
            "mean_missing_bsd": float(np.mean(vals_miss)) if vals_miss else float("nan"),
            "n_missing": len(vals_miss),
        })

    boots = {k: paired_bootstrap_ci(v) for k, v in paired.items() if v}
    # Learned incremental benefit
    learned_benefit = boots.get("gated_minus_classical_residual", {})
    conclusion = {
        "learned_features_incremental": (
            "YES" if learned_benefit.get("lo", -1) > 0.01 else
            "NEGLIGIBLE" if abs(learned_benefit.get("mean", 0)) < 0.01 else
            "NO"
        ),
        "overall_superiority_vs_bsd": (
            "NO" if boots.get("residual_gated_minus_bsd", {}).get("hi", 1) < 0 else "UNCLEAR"
        ),
        "prior_vs_adaptation": (
            "adaptation_helps_vs_prior_static"
            if boots.get("residual_gated_minus_prior_static", {}).get("lo", -1) > 0
            else "prior_explains_most"
        ),
    }
    meta = {"aggregate": agg, "bootstrap": boots, "conclusion": conclusion, "n_seeds": len(SEEDS), "gate": gate.__dict__}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
