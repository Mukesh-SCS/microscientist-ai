#!/usr/bin/env python3
"""Complete frozen 100-specimen factorial without altering the preserved n=40 run.

Preserves: experiments/adaptive_measurement/factorial/n40_preserved/
Writes:    experiments/adaptive_measurement/factorial/n100/
Uses frozen protocol + unchanged MAE seed0 checkpoint.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from microscientist_core.adaptive.candidates import attach_embeddings, spatial_only_features
from microscientist_core.adaptive.evaluation import auc_coverage, coverage_top_decile, paired_bootstrap_ci
from microscientist_core.adaptive.features import Candidate, generate_candidates
from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_benchmark import select_by_score, select_random, _windows_from_picks
from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen, load_protocol

OUT = ROOT / "experiments" / "adaptive_measurement" / "factorial" / "n100"
PRESERVED = ROOT / "experiments" / "adaptive_measurement" / "factorial" / "n40_preserved"
PROTO = ROOT / "experiments" / "representation_learning" / "microencoder" / "protocol" / "protocol_freeze.json"
CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
SIDE, BUDGET, PITCH = 24, 5, 0.05
# Match training patch size (64). Prior n40 used min(64, side*2)=48 — document both.
PATCH_PX = 64


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_encoder(device: str = "cpu"):
    from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint

    loaded = load_encoder_checkpoint(CKPT, device=device)
    stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
    return EmbeddingExtractor(loaded["model"], stats=stats, device=device), loaded


def _stack(maps: dict) -> dict:
    st = {"se": maps["se"].astype(np.float32)}
    if maps.get("ne") is not None:
        st.update(
            {
                "bsd_ne": maps["ne"].astype(np.float32),
                "bsd_nw": maps["nw"].astype(np.float32),
                "bsd_se": maps["seq"].astype(np.float32),
                "bsd_sw": maps["sw"].astype(np.float32),
            }
        )
    return st


def run_session(cands, maps, surr: SurrogateConfig, *, static: bool, shared_init: bool) -> dict:
    sess = MicroAdaptiveSession(
        field_id=f"s{maps['seed']}",
        se=maps["se"],
        afm=maps["afm"],
        pitch_y_um=PITCH,
        pitch_x_um=PITCH,
        candidates=list(cands),
        side=SIDE,
        budget_k=BUDGET,
        surrogate_cfg=surr,
        label="SYNTHETIC_FACTORIAL_N100",
    )
    return sess.run_automatic(shared_init=shared_init, static=static)


def picks_from_summary(summary, cands):
    by_id = {c.cand_id: c for c in cands}
    out = []
    for s in summary["steps"]:
        c = by_id.get(s["cand_id"])
        if c:
            out.append({"cy": c.cy, "cx": c.cx, "cand_id": c.cand_id})
    return out, sum(1 for s in summary["steps"] if not s.get("observable", True))


def evaluate_spec(spec, extractor) -> List[dict]:
    maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="test").generate()
    has_bsd = maps.get("gmag") is not None
    cands = generate_candidates(
        se=maps["se"],
        gmag=maps.get("gmag"),
        qsum=maps.get("qsum"),
        side=SIDE,
        pitch_y_um=PITCH,
        pitch_x_um=PITCH,
        stride=8,
        field_id=f"t{spec['seed']}",
    )
    rows = []
    if not cands:
        rows.append(
            {
                "seed": spec["seed"],
                "scenario": spec["scenario"],
                "method": "FAILED_NO_CANDIDATES",
                "K": BUDGET,
                "coverage": float("nan"),
                "n_proxy": 0,
                "runtime_s": "",
                "n_unobservable": "",
                "has_bsd": int(has_bsd),
                "label": "SYNTHETIC_FACTORIAL_N100",
            }
        )
        return rows

    methods = {}
    runtimes = {}
    unobs = {}

    t0 = time.time()
    methods["random"] = select_random(cands, BUDGET, seed=spec["seed"] + 3, redundancy_um=1.2)
    runtimes["random"] = time.time() - t0
    unobs["random"] = 0

    t0 = time.time()
    methods["se_intensity"] = select_by_score(cands, BUDGET, 1.2, lambda c: c.features[0])
    runtimes["se_intensity"] = time.time() - t0
    unobs["se_intensity"] = 0

    if has_bsd:
        t0 = time.time()
        methods["bsd_magnitude"] = select_by_score(cands, BUDGET, 1.2, lambda c: c.features[3])
        runtimes["bsd_magnitude"] = time.time() - t0
        unobs["bsd_magnitude"] = 0
        t0 = time.time()
        methods["equal_weight_fusion"] = select_by_score(
            cands, BUDGET, 1.2, lambda c: 0.5 * c.features[0] + 0.5 * c.features[3]
        )
        runtimes["equal_weight_fusion"] = time.time() - t0
        unobs["equal_weight_fusion"] = 0

    surr_c = SurrogateConfig(mode="classical", seed=spec["seed"])
    t0 = time.time()
    sum_a = run_session(cands, maps, surr_c, static=True, shared_init=True)
    methods["A_classical_static"], unobs["A_classical_static"] = picks_from_summary(sum_a, cands)
    runtimes["A_classical_static"] = time.time() - t0

    t0 = time.time()
    sum_b = run_session(cands, maps, surr_c, static=False, shared_init=True)
    methods["B_classical_adaptive"], unobs["B_classical_adaptive"] = picks_from_summary(sum_b, cands)
    runtimes["B_classical_adaptive"] = time.time() - t0

    spat = spatial_only_features(cands)
    surr_s = SurrogateConfig(mode="spatial", seed=spec["seed"])
    t0 = time.time()
    sum_s = run_session(spat, maps, surr_s, static=False, shared_init=False)
    methods["spatial_only_adaptive"], unobs["spatial_only_adaptive"] = picks_from_summary(sum_s, spat)
    runtimes["spatial_only_adaptive"] = time.time() - t0

    if extractor is not None:
        centers = [(c.cy, c.cx) for c in cands]
        emb = extractor.embed_candidates(_stack(maps), centers, patch_px=PATCH_PX)
        learned = [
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
            for c, e in zip(cands, emb)
        ]
        hybrid = attach_embeddings(cands, emb)
        surr_l = SurrogateConfig(mode="learned", seed=spec["seed"])
        t0 = time.time()
        sum_c = run_session(learned, maps, surr_l, static=True, shared_init=True)
        methods["C_learned_static"], unobs["C_learned_static"] = picks_from_summary(sum_c, learned)
        runtimes["C_learned_static"] = time.time() - t0
        t0 = time.time()
        sum_d = run_session(learned, maps, surr_l, static=False, shared_init=True)
        methods["D_learned_adaptive"], unobs["D_learned_adaptive"] = picks_from_summary(sum_d, learned)
        runtimes["D_learned_adaptive"] = time.time() - t0
        surr_h = SurrogateConfig(mode="hybrid", seed=spec["seed"])
        t0 = time.time()
        sum_h = run_session(hybrid, maps, surr_h, static=False, shared_init=True)
        methods["hybrid_classical_learned_adaptive"], unobs["hybrid_classical_learned_adaptive"] = picks_from_summary(
            sum_h, hybrid
        )
        runtimes["hybrid_classical_learned_adaptive"] = time.time() - t0

    for name, picks in methods.items():
        wins = _windows_from_picks(picks, SIDE)
        covs = []
        for k in range(1, len(wins) + 1):
            cov_k = coverage_top_decile(wins[:k], maps["afm"], PITCH)
            covs.append(cov_k["coverage"])
            rows.append(
                {
                    "seed": spec["seed"],
                    "scenario": spec["scenario"],
                    "method": name,
                    "K": k,
                    "coverage": cov_k["coverage"],
                    "n_proxy": cov_k["n_proxy"],
                    "runtime_s": runtimes.get(name, ""),
                    "n_unobservable": unobs.get(name, ""),
                    "has_bsd": int(has_bsd),
                    "label": "SYNTHETIC_FACTORIAL_N100",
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
                    "runtime_s": runtimes.get(name, ""),
                    "n_unobservable": unobs.get(name, ""),
                    "has_bsd": int(has_bsd),
                    "label": "SYNTHETIC_FACTORIAL_N100",
                }
            )
    return rows


def aggregate(rows: List[dict]) -> dict:
    # K=5 aggregates
    agg = []
    methods = sorted({r["method"] for r in rows if r["K"] == 5 or r["K"] == "5"})
    for m in methods:
        vals = [float(r["coverage"]) for r in rows if r["method"] == m and str(r["K"]) == "5" and np.isfinite(float(r["coverage"]))]
        rts = [float(r["runtime_s"]) for r in rows if r["method"] == m and str(r["K"]) == "5" and r.get("runtime_s") not in ("", None)]
        uobs = [float(r["n_unobservable"]) for r in rows if r["method"] == m and str(r["K"]) == "5" and r.get("n_unobservable") not in ("", None)]
        agg.append(
            {
                "method": m,
                "mean": float(np.mean(vals)) if vals else float("nan"),
                "median": float(np.median(vals)) if vals else float("nan"),
                "std": float(np.std(vals)) if vals else float("nan"),
                "n": len(vals),
                "mean_runtime_s": float(np.mean(rts)) if rts else float("nan"),
                "mean_unobservable": float(np.mean(uobs)) if uobs else float("nan"),
            }
        )

    # Modality splits for BSD methods
    modality = []
    for m in ("bsd_magnitude", "equal_weight_fusion", "B_classical_adaptive", "se_intensity"):
        for flag, label in ((1, "complete_modality"), (0, "missing_bsd")):
            vals = [
                float(r["coverage"])
                for r in rows
                if r["method"] == m and str(r["K"]) == "5" and int(r.get("has_bsd", 1)) == flag and np.isfinite(float(r["coverage"]))
            ]
            if vals or m in ("bsd_magnitude", "equal_weight_fusion"):
                modality.append({"method": m, "subset": label, "mean": float(np.mean(vals)) if vals else float("nan"), "n": len(vals)})

    # Paired bootstraps on K=5
    by_seed_method = defaultdict(dict)
    for r in rows:
        if str(r["K"]) != "5":
            continue
        by_seed_method[int(r["seed"])][r["method"]] = float(r["coverage"])
    boots = {}
    pairs = [
        ("B_minus_A", "B_classical_adaptive", "A_classical_static"),
        ("D_minus_C", "D_learned_adaptive", "C_learned_static"),
        ("B_minus_D", "B_classical_adaptive", "D_learned_adaptive"),
        ("B_minus_bsd", "B_classical_adaptive", "bsd_magnitude"),
        ("B_minus_spatial", "B_classical_adaptive", "spatial_only_adaptive"),
        ("hybrid_minus_B", "hybrid_classical_learned_adaptive", "B_classical_adaptive"),
    ]
    for name, a, b in pairs:
        deltas = []
        for seed, md in by_seed_method.items():
            if a in md and b in md and np.isfinite(md[a]) and np.isfinite(md[b]):
                deltas.append(md[a] - md[b])
        boots[name] = paired_bootstrap_ci(deltas)

    # AUC aggregate
    auc_agg = []
    for m in methods:
        vals = [float(r["coverage"]) for r in rows if r["method"] == m and r["K"] == "AUC" and np.isfinite(float(r["coverage"]))]
        if vals:
            auc_agg.append({"method": m, "mean_auc": float(np.mean(vals)), "std_auc": float(np.std(vals)), "n": len(vals)})

    # Cumulative K curves
    kcurve = []
    for m in methods:
        for k in range(1, 6):
            vals = [float(r["coverage"]) for r in rows if r["method"] == m and str(r["K"]) == str(k) and np.isfinite(float(r["coverage"]))]
            if vals:
                kcurve.append({"method": m, "K": k, "mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)})

    return {"aggregate_K5": agg, "auc": auc_agg, "k_curves": kcurve, "modality": modality, "bootstrap": boots}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    proto = load_protocol(PROTO)
    assert len(proto["test"]) == 100
    extractor, loaded = _load_encoder("cpu")
    ckpt_sha = _sha(CKPT)

    # Run ALL 100 with identical settings (complete benchmark). Preserve n40 separately.
    all_rows: List[dict] = []
    for i, spec in enumerate(proto["test"]):
        rows = evaluate_spec(spec, extractor)
        all_rows.extend(rows)
        if (i + 1) % 10 == 0:
            print(f"completed {i+1}/100", flush=True)

    path = OUT / "factorial_comparison.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)

    summary = aggregate(all_rows)
    with (OUT / "factorial_aggregate_K5.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["aggregate_K5"][0].keys()))
        w.writeheader()
        w.writerows(summary["aggregate_K5"])
    with (OUT / "factorial_auc.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["auc"][0].keys()))
        w.writeheader()
        w.writerows(summary["auc"])
    with (OUT / "factorial_k_curves.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary["k_curves"][0].keys()))
        w.writeheader()
        w.writerows(summary["k_curves"])
    with (OUT / "factorial_modality.csv").open("w", newline="") as f:
        if summary["modality"]:
            w = csv.DictWriter(f, fieldnames=list(summary["modality"][0].keys()))
            w.writeheader()
            w.writerows(summary["modality"])

    meta = {
        "n_test": 100,
        "protocol_sha256": proto.get("protocol_sha256"),
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_sha256": ckpt_sha,
        "patch_px_embedding": PATCH_PX,
        "note_patch": "n100 uses training-matched 64px embeddings; n40_preserved used 48px — do not pool without documenting",
        "n40_preserved": str(PRESERVED.relative_to(ROOT)),
        "encoder_config_hash": loaded.get("config", {}).get("config_hash"),
        "bootstrap": summary["bootstrap"],
        "aggregate_K5": summary["aggregate_K5"],
        "label": "SYNTHETIC_FACTORIAL_N100",
    }
    (OUT / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(json.dumps({"n": 100, "bootstrap_B_minus_A": summary["bootstrap"].get("B_minus_A"), "top": summary["aggregate_K5"][:5]}, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
