#!/usr/bin/env python3
"""Final learned-kernel diagnostic: GP feature-lengthscale collapse fix.

Development-only parameter selection. No GPU training.
If justified, freeze and evaluate on fresh independent seeds (3000+).
Preserves prior factorial / residual results unchanged.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.evaluation import coverage_top_decile, paired_bootstrap_ci
from microscientist_core.adaptive.features import Candidate, generate_candidates, local_afm_relief
from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_benchmark import _windows_from_picks
from microscientist_core.adaptive.synthetic_world_v2 import SCENARIOS, SyntheticSpecimen, load_protocol
from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint

OUT = ROOT / "experiments" / "representation_learning" / "diagnostics" / "learned_kernel_fix"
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


def median_pairwise_l2(Z: np.ndarray) -> float:
    Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-8)
    # subsample for speed
    if len(Z) > 400:
        rng = np.random.default_rng(0)
        idx = rng.choice(len(Z), 400, replace=False)
        Z = Z[idx]
    d = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=-1)
    return float(np.median(d[np.triu_indices(len(Z), 1)]))


def run_learned_gp(cands, emb, maps, *, feature_ls: float, static: bool) -> float:
    learned = [
        Candidate(
            cand_id=c.cand_id, cy=c.cy, cx=c.cx, r0=c.r0, c0=c.c0, r1=c.r1, c1=c.c1,
            y_um=c.y_um, x_um=c.x_um, features=np.asarray(e, float), prior_score=float(np.mean(e)),
        )
        for c, e in zip(cands, emb)
    ]
    # SurrogateConfig doesn't expose feature_lengthscale on SurrogateConfig - use AdaptiveGP via session
    from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig, AdaptiveGPPlanner
    from microscientist_core.adaptive.observation_store import ObservationStore

    cfg = AdaptiveGPConfig(
        seed=int(maps["seed"]),
        lengthscale_um=1.5,
        feature_lengthscale=feature_ls,
        use_feature_kernel=True,
        beta=1.5,
        redundancy_um=1.2,
    )
    gp = AdaptiveGPPlanner(learned, cfg)
    store = ObservationStore(afm=maps["afm"], side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH)
    picks = []
    static_q = []
    for step in range(BUDGET):
        if static and step == 1 and picks:
            static_q = gp.static_topk(BUDGET - 1)
        if static and step >= 1 and static_q:
            prop = static_q.pop(0)
        else:
            prop = gp.propose_next()
        if prop is None:
            break
        store.lock(prop)
        rev = store.reveal()
        if rev.get("status") == "ok":
            gp.observe(prop["cand_id"], float(rev["relief"]) if rev["observable"] else float("nan"), observable=bool(rev["observable"]))
            picks.append({"cy": prop["cy"], "cx": prop["cx"]})
    wins = _windows_from_picks(picks, SIDE)
    return coverage_top_decile(wins, maps["afm"], PITCH)["coverage"]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proto = load_protocol(PROTO)
    loaded = load_encoder_checkpoint(CKPT, device="cpu")
    stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
    ext = EmbeddingExtractor(loaded["model"], stats=stats, device="cpu")

    # --- Development lengthscale selection ---
    emb_all = []
    for spec in proto["development"][:15]:
        maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="development").generate()
        cands = generate_candidates(
            se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
            side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=12, field_id=f"d{spec['seed']}",
        )
        if not cands:
            continue
        st = {"se": maps["se"].astype(np.float32)}
        if maps.get("ne") is not None:
            st.update({
                "bsd_ne": maps["ne"].astype(np.float32), "bsd_nw": maps["nw"].astype(np.float32),
                "bsd_se": maps["seq"].astype(np.float32), "bsd_sw": maps["sw"].astype(np.float32),
            })
        emb_all.append(ext.embed_candidates(st, [(c.cy, c.cx) for c in cands], patch_px=64))
    Z = np.vstack(emb_all)
    med_d = median_pairwise_l2(Z)
    # Development-derived length scale: median pairwise distance (keeps RBF ~ e^{-0.5} at median)
    ls_dev = float(max(med_d, 1e-3))
    ls_orig = 1.0
    # Composite scale suggestion: geometric mean of classical-ish 1.5 and med_d
    ls_composite = float(np.sqrt(1.5 * ls_dev))

    hold = proto["development"][20:30]
    rows = []
    for spec in hold:
        maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="development").generate()
        cands = generate_candidates(
            se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
            side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=8, field_id=f"h{spec['seed']}",
        )
        if not cands:
            continue
        st = {"se": maps["se"].astype(np.float32)}
        if maps.get("ne") is not None:
            st.update({
                "bsd_ne": maps["ne"].astype(np.float32), "bsd_nw": maps["nw"].astype(np.float32),
                "bsd_se": maps["seq"].astype(np.float32), "bsd_sw": maps["sw"].astype(np.float32),
            })
        emb = ext.embed_candidates(st, [(c.cy, c.cx) for c in cands], patch_px=64)
        # Classical adaptive reference
        sess = MicroAdaptiveSession(
            field_id=f"h{spec['seed']}", se=maps["se"], afm=maps["afm"],
            pitch_y_um=PITCH, pitch_x_um=PITCH, candidates=cands, side=SIDE, budget_k=BUDGET,
            surrogate_cfg=SurrogateConfig(mode="classical", seed=spec["seed"]), label="DEV",
        )
        sm = sess.run_automatic(shared_init=True, static=False)
        by = {c.cand_id: c for c in cands}
        picks_b = [{"cy": by[s["cand_id"]].cy, "cx": by[s["cand_id"]].cx} for s in sm["steps"] if s["cand_id"] in by]
        cov_b = coverage_top_decile(_windows_from_picks(picks_b, SIDE), maps["afm"], PITCH)["coverage"]
        cov_orig = run_learned_gp(cands, emb, maps, feature_ls=ls_orig, static=False)
        cov_dev = run_learned_gp(cands, emb, maps, feature_ls=ls_dev, static=False)
        cov_comp = run_learned_gp(cands, emb, maps, feature_ls=ls_composite, static=False)
        rows.append({
            "seed": spec["seed"], "scenario": spec["scenario"],
            "classical_adaptive": cov_b,
            "learned_ls_orig": cov_orig,
            "learned_ls_dev": cov_dev,
            "learned_ls_composite": cov_comp,
        })

    mean = {k: float(np.nanmean([r[k] for r in rows])) for k in ("classical_adaptive", "learned_ls_orig", "learned_ls_dev", "learned_ls_composite")}
    delta_dev = [r["learned_ls_dev"] - r["learned_ls_orig"] for r in rows]
    delta_vs_classical = [r["learned_ls_dev"] - r["classical_adaptive"] for r in rows]
    boot_fix = paired_bootstrap_ci(delta_dev)
    boot_vs_c = paired_bootstrap_ci(delta_vs_classical)

    # Justify freeze only if scaled kernel beats collapsed kernel with supportive CI and approaches classical
    go = bool(boot_fix["mean"] > 0.02 and boot_fix["lo"] > 0.0)
    # Still require not claiming superiority if below classical
    decision = {
        "decision": "GO_INDEPENDENT_EVAL" if go else "NO-GO",
        "median_pairwise_l2": med_d,
        "ls_original": ls_orig,
        "ls_development": ls_dev,
        "ls_composite": ls_composite,
        "rbf_at_median_orig": float(np.exp(-0.5 * (med_d / ls_orig) ** 2)),
        "rbf_at_median_dev": float(np.exp(-0.5 * (med_d / ls_dev) ** 2)),
        "holdout_means": mean,
        "bootstrap_dev_minus_orig": boot_fix,
        "bootstrap_dev_minus_classical": boot_vs_c,
        "reason": (
            "Development-derived feature lengthscale improves learned-GP over collapsed ls=1"
            if go
            else "Scaled kernel does not clear development GO threshold vs collapsed baseline; retain classical methods as primary."
        ),
    }

    freeze = {
        "feature_lengthscale": ls_dev if go else ls_orig,
        "lengthscale_um": 1.5,
        "go": go,
        "frozen_from": "development_holdout",
        "checkpoint": str(CKPT.relative_to(ROOT)),
    }
    (OUT / "kernel_freeze.json").write_text(json.dumps(freeze, indent=2))
    (OUT / "development_decision.json").write_text(json.dumps(decision, indent=2))
    (OUT / "development_rows.json").write_text(json.dumps(rows, indent=2))

    # Independent eval only if GO — fresh seeds 3000+
    if go:
        ind_rows = []
        deltas = []
        for i, seed in enumerate(range(3000, 3020)):
            scenario = SCENARIOS[i % len(SCENARIOS)]
            maps = SyntheticSpecimen(seed=seed, scenario=scenario, split="test").generate()
            cands = generate_candidates(
                se=maps["se"], gmag=maps.get("gmag"), qsum=maps.get("qsum"),
                side=SIDE, pitch_y_um=PITCH, pitch_x_um=PITCH, stride=8, field_id=f"k{seed}",
            )
            if not cands:
                continue
            st = {"se": maps["se"].astype(np.float32)}
            if maps.get("ne") is not None:
                st.update({
                    "bsd_ne": maps["ne"].astype(np.float32), "bsd_nw": maps["nw"].astype(np.float32),
                    "bsd_se": maps["seq"].astype(np.float32), "bsd_sw": maps["sw"].astype(np.float32),
                })
            emb = ext.embed_candidates(st, [(c.cy, c.cx) for c in cands], patch_px=64)
            sess = MicroAdaptiveSession(
                field_id=f"k{seed}", se=maps["se"], afm=maps["afm"],
                pitch_y_um=PITCH, pitch_x_um=PITCH, candidates=cands, side=SIDE, budget_k=BUDGET,
                surrogate_cfg=SurrogateConfig(mode="classical", seed=seed), label="IND",
            )
            sm = sess.run_automatic(shared_init=True, static=False)
            by = {c.cand_id: c for c in cands}
            picks_b = [{"cy": by[s["cand_id"]].cy, "cx": by[s["cand_id"]].cx} for s in sm["steps"] if s["cand_id"] in by]
            cov_b = coverage_top_decile(_windows_from_picks(picks_b, SIDE), maps["afm"], PITCH)["coverage"]
            cov_o = run_learned_gp(cands, emb, maps, feature_ls=ls_orig, static=False)
            cov_d = run_learned_gp(cands, emb, maps, feature_ls=ls_dev, static=False)
            ind_rows.append({"seed": seed, "scenario": scenario, "classical": cov_b, "ls_orig": cov_o, "ls_dev": cov_d})
            deltas.append(cov_d - cov_b)
        meta = {
            "n": len(ind_rows),
            "seeds": list(range(3000, 3020)),
            "means": {k: float(np.nanmean([r[k] for r in ind_rows])) for k in ("classical", "ls_orig", "ls_dev")},
            "bootstrap_ls_dev_minus_classical": paired_bootstrap_ci(deltas),
            "note": "Independent of factorial 1000-1099 and residual 2000-2039",
        }
        (OUT / "independent_eval.json").write_text(json.dumps({"rows": ind_rows, "meta": meta}, indent=2))
        decision["independent"] = meta

    print(json.dumps(decision, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
