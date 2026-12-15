#!/usr/bin/env python3
"""Independent synthetic evaluation for reliability-gated residual GP.

Uses NEW seeds (2000+) — does not touch the frozen 100-specimen factorial.
Gate parameters frozen in gate_freeze_v1.json from development GO/NO-GO.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.reliability_gated_acquisition.method_v1 import ReliabilityGateConfig, run_residual_budget
from microscientist_core.adaptive.evaluation import auc_coverage, coverage_top_decile, paired_bootstrap_ci
from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_benchmark import select_by_score, select_random, _windows_from_picks
from microscientist_core.adaptive.synthetic_world_v2 import SCENARIOS, SyntheticSpecimen

OUT = ROOT / "experiments" / "reliability_gated_acquisition" / "independent_eval"
GATE = ROOT / "experiments" / "reliability_gated_acquisition" / "gate_freeze_v1.json"
CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
SIDE, BUDGET, PITCH = 24, 5, 0.05
# Independent seeds — never used in factorial 1000-1099 or development 1-30
N_TEST = 40
SEEDS = list(range(2000, 2000 + N_TEST))


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    decision = json.loads((GATE.parent / "development_gating_decision.json").read_text())
    if decision.get("decision") != "GO":
        (OUT / "STATUS.json").write_text(json.dumps({"status": "SKIPPED_NO_GO", "decision": decision}))
        print("SKIPPED — development NO-GO")
        return 0

    gate = ReliabilityGateConfig(**json.loads(GATE.read_text()))
    extractor = None
    if gate.go and gate.learned_weight > 0:
        from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint

        loaded = load_encoder_checkpoint(CKPT, device="cpu")
        stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
        extractor = EmbeddingExtractor(loaded["model"], stats=stats, device="cpu")

    rows = []
    deltas = []
    for i, seed in enumerate(SEEDS):
        scenario = SCENARIOS[i % len(SCENARIOS)]
        maps = SyntheticSpecimen(seed=seed, scenario=scenario, split="test").generate()
        cands = generate_candidates(
            se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
            side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=8, field_id=f"ind{seed}",
        )
        if not cands:
            continue
        emb = None
        if extractor is not None:
            st = {"se": maps["se"].astype(np.float32)}
            if maps.get("ne") is not None:
                st.update({
                    "bsd_ne": maps["ne"].astype(np.float32),
                    "bsd_nw": maps["nw"].astype(np.float32),
                    "bsd_se": maps["seq"].astype(np.float32),
                    "bsd_sw": maps["sw"].astype(np.float32),
                })
            emb = extractor.embed_candidates(st, [(c.cy, c.cx) for c in cands], patch_px=64)

        methods = {}
        methods["random"] = select_random(cands, BUDGET, seed=seed + 9, redundancy_um=1.2)
        methods["se_intensity"] = select_by_score(cands, BUDGET, 1.2, lambda c: c.features[0])
        if maps.get("gmag") is not None:
            methods["bsd_magnitude"] = select_by_score(cands, BUDGET, 1.2, lambda c: c.features[3])

        by_id = {c.cand_id: c for c in cands}
        for label, static in (("A_classical_static", True), ("B_classical_adaptive", False)):
            sess = MicroAdaptiveSession(
                field_id=f"ind{seed}{label}", se=maps["se"], afm=maps["afm"],
                pitch_y_um=PITCH, pitch_x_um=PITCH, candidates=cands, side=SIDE, budget_k=BUDGET,
                surrogate_cfg=SurrogateConfig(mode="classical", seed=seed),
                label="INDEPENDENT_EXT",
            )
            sm = sess.run_automatic(shared_init=True, static=static)
            methods[label] = [{"cy": by_id[s["cand_id"]].cy, "cx": by_id[s["cand_id"]].cx} for s in sm["steps"] if s["cand_id"] in by_id]

        # Residual adaptive (gated)
        out_r = run_residual_budget(cands, maps["afm"], SIDE, PITCH, gate, budget_k=BUDGET, learned_feats=emb, static_after_init=False)
        methods["residual_reliability_gated"] = [{"cy": s["cy"], "cx": s["cx"]} for s in out_r["steps"]]
        # Classical-kernel residual only (force learned_weight=0)
        gate_c = ReliabilityGateConfig(**{**gate.__dict__, "learned_weight": 0.0, "go": False})
        out_rc = run_residual_budget(cands, maps["afm"], SIDE, PITCH, gate_c, budget_k=BUDGET, learned_feats=None, static_after_init=False)
        methods["residual_classical_kernel"] = [{"cy": s["cy"], "cx": s["cx"]} for s in out_rc["steps"]]

        for name, picks in methods.items():
            wins = _windows_from_picks(picks, SIDE)
            covs = []
            for k in range(1, len(wins) + 1):
                ck = coverage_top_decile(wins[:k], maps["afm"], PITCH)
                covs.append(ck["coverage"])
                rows.append({
                    "seed": seed, "scenario": scenario, "method": name, "K": k,
                    "coverage": ck["coverage"], "has_bsd": int(maps.get("gmag") is not None),
                    "label": "INDEPENDENT_RELIABILITY_GATED",
                })
            rows.append({
                "seed": seed, "scenario": scenario, "method": name, "K": "AUC",
                "coverage": auc_coverage(covs), "has_bsd": int(maps.get("gmag") is not None),
                "label": "INDEPENDENT_RELIABILITY_GATED",
            })

        cb = coverage_top_decile(_windows_from_picks(methods["B_classical_adaptive"], SIDE), maps["afm"], PITCH)["coverage"]
        cr = coverage_top_decile(_windows_from_picks(methods["residual_reliability_gated"], SIDE), maps["afm"], PITCH)["coverage"]
        deltas.append(cr - cb)
        if (i + 1) % 10 == 0:
            print(f"independent {i+1}/{N_TEST}", flush=True)

    with (OUT / "independent_comparison.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    agg = []
    for m in sorted({r["method"] for r in rows if r["K"] == 5}):
        vals = [float(r["coverage"]) for r in rows if r["method"] == m and r["K"] == 5]
        agg.append({"method": m, "mean": float(np.mean(vals)), "median": float(np.median(vals)), "std": float(np.std(vals)), "n": len(vals)})
    boot = paired_bootstrap_ci(deltas)
    meta = {
        "n": N_TEST,
        "seeds": SEEDS,
        "gate": gate.__dict__,
        "bootstrap_residual_minus_B": boot,
        "aggregate_K5": agg,
        "note": "Independent of frozen factorial 1000-1099. Negative results retained.",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
