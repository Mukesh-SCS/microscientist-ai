#!/usr/bin/env python3
"""Development-only GO/NO-GO for reliability-gated residual GP.

Freezes ReliabilityGateConfig before any independent test evaluation.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from experiments.reliability_gated_acquisition.method_v1 import (
    ReliabilityGateConfig,
    classical_prior,
    run_residual_budget,
)
from microscientist_core.adaptive.evaluation import coverage_top_decile, paired_bootstrap_ci
from microscientist_core.adaptive.features import generate_candidates, local_afm_relief
from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_benchmark import _windows_from_picks
from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen, load_protocol

OUT = ROOT / "experiments" / "reliability_gated_acquisition"
PROTO = ROOT / "experiments" / "representation_learning" / "microencoder" / "protocol" / "protocol_freeze.json"
CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
SIDE, BUDGET, PITCH = 24, 5, 0.05


def _spearman(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    ra = a[m].argsort().argsort().astype(float)
    rb = b[m].argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proto = load_protocol(PROTO)
    # Development specimens only for gating decision
    specs = proto["development"]  # 30
    fit, hold = specs[:20], specs[20:]

    # Optional embeddings
    extractor = None
    try:
        from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint

        loaded = load_encoder_checkpoint(CKPT, device="cpu")
        stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
        extractor = EmbeddingExtractor(loaded["model"], stats=stats, device="cpu")
    except Exception as exc:  # noqa: BLE001
        (OUT / "encoder_load_warning.txt").write_text(str(exc))

    # Probe: Spearman of classical prior and MAE embeds vs residual relief on fit set
    prior_vals, resid_vals, emb_means = [], [], []
    for spec in fit:
        maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="development").generate()
        cands = generate_candidates(
            se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
            side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=12, field_id=f"g{spec['seed']}",
        )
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
        for i, c in enumerate(cands):
            st = local_afm_relief(maps["afm"], cy=c.cy, cx=c.cx, side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH)
            if not st["observable"]:
                continue
            pr = classical_prior(c)
            prior_vals.append(pr)
            resid_vals.append(float(st["relief"]) - pr)
            if emb is not None:
                emb_means.append(float(np.mean(emb[i])))

    sp_prior = _spearman(np.asarray(prior_vals), np.asarray(resid_vals) + np.asarray(prior_vals))
    sp_learned_resid = _spearman(np.asarray(emb_means), np.asarray(resid_vals)) if emb_means else float("nan")

    # Gate decision
    learned_w = 0.0
    go_learned = bool(np.isfinite(sp_learned_resid) and sp_learned_resid >= 0.15)
    if go_learned:
        learned_w = 0.25  # modest contribution only
    # Residual classical GP is always candidate; overall method GO if it beats classical adaptive on holdout
    gate_proto = ReliabilityGateConfig(
        learned_weight=learned_w,
        go=go_learned,
        go_reason=f"learned_spearman_vs_residual={sp_learned_resid}; threshold=0.15",
        min_learned_spearman=0.15,
        beta0=1.5,
        beta_gamma=1.0,
        classical_feature_ls=1.5,
        learned_feature_ls=3.0,
    )

    def cov_for(picks, afm):
        wins = _windows_from_picks(picks, SIDE)
        return coverage_top_decile(wins, afm, PITCH)["coverage"]

    rows = []
    deltas_resid_minus_B = []
    for spec in hold:
        maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="development").generate()
        cands = generate_candidates(
            se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
            side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=8, field_id=f"h{spec['seed']}",
        )
        if not cands:
            continue
        emb = None
        if extractor is not None and gate_proto.go:
            st = {"se": maps["se"].astype(np.float32)}
            if maps.get("ne") is not None:
                st.update({
                    "bsd_ne": maps["ne"].astype(np.float32),
                    "bsd_nw": maps["nw"].astype(np.float32),
                    "bsd_se": maps["seq"].astype(np.float32),
                    "bsd_sw": maps["sw"].astype(np.float32),
                })
            emb = extractor.embed_candidates(st, [(c.cy, c.cx) for c in cands], patch_px=64)

        # Classical adaptive (existing)
        sess = MicroAdaptiveSession(
            field_id=f"h{spec['seed']}", se=maps["se"], afm=maps["afm"],
            pitch_y_um=PITCH, pitch_x_um=PITCH, candidates=cands, side=SIDE, budget_k=BUDGET,
            surrogate_cfg=SurrogateConfig(mode="classical", seed=spec["seed"]),
            label="DEV_GATE",
        )
        sum_b = sess.run_automatic(shared_init=True, static=False)
        by_id = {c.cand_id: c for c in cands}
        picks_b = [{"cy": by_id[s["cand_id"]].cy, "cx": by_id[s["cand_id"]].cx} for s in sum_b["steps"] if s["cand_id"] in by_id]
        cov_b = cov_for(picks_b, maps["afm"])

        # Classical static
        sess_a = MicroAdaptiveSession(
            field_id=f"h{spec['seed']}a", se=maps["se"], afm=maps["afm"],
            pitch_y_um=PITCH, pitch_x_um=PITCH, candidates=cands, side=SIDE, budget_k=BUDGET,
            surrogate_cfg=SurrogateConfig(mode="classical", seed=spec["seed"]),
            label="DEV_GATE",
        )
        sum_a = sess_a.run_automatic(shared_init=True, static=True)
        picks_a = [{"cy": by_id[s["cand_id"]].cy, "cx": by_id[s["cand_id"]].cx} for s in sum_a["steps"] if s["cand_id"] in by_id]
        cov_a = cov_for(picks_a, maps["afm"])

        # Residual GP (classical kernel; learned weight per gate)
        out_r = run_residual_budget(
            cands, maps["afm"], SIDE, PITCH, gate_proto,
            budget_k=BUDGET, learned_feats=emb, static_after_init=False,
        )
        picks_r = [{"cy": s["cy"], "cx": s["cx"]} for s in out_r["steps"]]
        cov_r = cov_for(picks_r, maps["afm"])

        # Residual static after init
        out_rs = run_residual_budget(
            cands, maps["afm"], SIDE, PITCH, gate_proto,
            budget_k=BUDGET, learned_feats=emb, static_after_init=True,
        )
        picks_rs = [{"cy": s["cy"], "cx": s["cx"]} for s in out_rs["steps"]]
        cov_rs = cov_for(picks_rs, maps["afm"])

        rows.append({
            "seed": spec["seed"], "scenario": spec["scenario"],
            "A_classical_static": cov_a, "B_classical_adaptive": cov_b,
            "residual_adaptive": cov_r, "residual_static": cov_rs,
        })
        deltas_resid_minus_B.append(cov_r - cov_b)

    boot = paired_bootstrap_ci(deltas_resid_minus_B)
    mean_r = float(np.nanmean([r["residual_adaptive"] for r in rows]))
    mean_b = float(np.nanmean([r["B_classical_adaptive"] for r in rows]))
    mean_a = float(np.nanmean([r["A_classical_static"] for r in rows]))

    # Method-level GO: residual adaptive must beat classical adaptive on holdout mean with CI excluding non-positive? 
    # Conservative: require mean improvement and lo>0 OR clear improvement over static with practical margin.
    method_go = bool(boot["mean"] > 0.01 and boot["lo"] > -0.005)
    # If not, NO-GO — retain classical
    decision = {
        "decision": "GO" if method_go else "NO-GO",
        "learned_features_enabled": gate_proto.go,
        "learned_weight": gate_proto.learned_weight,
        "spearman_prior_vs_relief": sp_prior,
        "spearman_learned_vs_residual": sp_learned_resid,
        "holdout_n": len(rows),
        "mean_A": mean_a,
        "mean_B": mean_b,
        "mean_residual_adaptive": mean_r,
        "bootstrap_residual_minus_B": boot,
        "gate": gate_proto.__dict__,
        "reason": (
            "Residual adaptive improves holdout classical adaptive with supportive bootstrap"
            if method_go
            else "Development holdout does not justify residual/reliability-gated extension over classical adaptive GP; retain classical methods."
        ),
    }
    # Freeze gate file regardless (learned_weight may be 0)
    frozen = ReliabilityGateConfig(
        **{**gate_proto.__dict__, "go": gate_proto.go and method_go, "go_reason": decision["reason"]}
    )
    (OUT / "gate_freeze_v1.json").write_text(json.dumps(frozen.__dict__, indent=2))
    (OUT / "development_gating_decision.json").write_text(json.dumps(decision, indent=2))
    (OUT / "development_holdout_rows.json").write_text(json.dumps(rows, indent=2))
    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
