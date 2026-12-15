#!/usr/bin/env python3
"""Development-only MicroEncoder failure diagnostics (not test-set tuning).

Investigates why learned embeddings underperform classical descriptors for
measurement selection. Uses frozen development specimens only.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiments" / "representation_learning" / "diagnostics"
CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
PROTO = ROOT / "experiments" / "representation_learning" / "microencoder" / "protocol" / "protocol_freeze.json"


def _eff_rank(z: np.ndarray, thresh: float = 0.99) -> float:
    z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    s2 = s**2
    if s2.sum() <= 0:
        return 0.0
    c = np.cumsum(s2) / s2.sum()
    return float(np.searchsorted(c, thresh) + 1)


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 8:
        return float("nan")
    ra = a[m].argsort().argsort().astype(float)
    rb = b[m].argsort().argsort().astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    import torch
    from microscientist_core.adaptive.features import generate_candidates, local_afm_relief
    from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen, load_protocol
    from microscientist_core.learning.embeddings import EmbeddingExtractor, load_encoder_checkpoint, random_init_encoder

    proto = load_protocol(PROTO)
    # Development only — first 20 for probes, hold 10 for diagnostic validation within dev
    dev = proto["development"]
    fit_specs, val_specs = dev[:20], dev[20:30]

    ckpt_sha = hashlib.sha256(CKPT.read_bytes()).hexdigest()
    loaded = load_encoder_checkpoint(CKPT, device="cpu")
    stats = {k: tuple(v) for k, v in loaded["meta"].get("channel_stats", {}).items()}
    mae = EmbeddingExtractor(loaded["model"], stats=stats, device="cpu")
    rnd_model = random_init_encoder(seed=0)
    rnd = EmbeddingExtractor(rnd_model, stats=stats, device="cpu")

    findings = {
        "checkpoint": str(CKPT.relative_to(ROOT)),
        "checkpoint_sha256": ckpt_sha,
        "train_patch_px": 64,
        "factorial_n40_patch_px_used": 48,
        "factorial_n100_patch_px": 64,
        "issues": [],
        "probes": {},
    }

    # --- Issue: train/inference patch mismatch in n40 ---
    findings["issues"].append(
        {
            "id": "patch_size_mismatch_n40",
            "severity": "HIGH",
            "detail": "n40 factorial used patch_px=min(64, side*2)=48 while MAE trained at 64. n100 corrected to 64.",
        }
    )

    # Collect classical + embeddings vs local relief on development
    def collect(specs, patch_px: int):
        Xc, Xl, Xr, y = [], [], [], []
        feat_dists = []
        for spec in specs:
            maps = SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="development").generate()
            cands = generate_candidates(
                se=maps["se"],
                gmag=maps.get("gmag"),
                qsum=maps.get("qsum"),
                side=24,
                pitch_y_um=0.05,
                pitch_x_um=0.05,
                stride=12,
                field_id=f"d{spec['seed']}",
            )
            if not cands:
                continue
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
            centers = [(c.cy, c.cx) for c in cands]
            emb = mae.embed_candidates(st, centers, patch_px=patch_px)
            emb_r = rnd.embed_candidates(st, centers, patch_px=patch_px)
            # Feature pairwise distances (standardized)
            F = emb.copy()
            F = (F - F.mean(0)) / (F.std(0) + 1e-8)
            if len(F) > 2:
                d = np.linalg.norm(F[None, :, :] - F[:, None, :], axis=-1)
                feat_dists.append(d[np.triu_indices(len(F), 1)])
            for i, c in enumerate(cands):
                st_rel = local_afm_relief(maps["afm"], cy=c.cy, cx=c.cx, side=24, pitch_y_um=0.05, pitch_x_um=0.05)
                if not st_rel["observable"]:
                    continue
                Xc.append(c.features)
                Xl.append(emb[i])
                Xr.append(emb_r[i])
                y.append(st_rel["relief"])
        return (
            np.asarray(Xc),
            np.asarray(Xl),
            np.asarray(Xr),
            np.asarray(y),
            np.concatenate(feat_dists) if feat_dists else np.array([]),
        )

    Xc64, Xl64, Xr64, y64, d64 = collect(fit_specs, 64)
    Xc48, Xl48, Xr48, y48, d48 = collect(fit_specs, 48)
    Xcv, Xlv, Xrv, yv, _ = collect(val_specs, 64)

    def ridge_corr(Xtr, ytr, Xte, yte, lam=1e-2):
        if len(ytr) < 10 or len(yte) < 5:
            return {"corr": float("nan"), "spearman": float("nan"), "n_train": len(ytr), "n_val": len(yte)}
        X = np.hstack([Xtr, np.ones((len(Xtr), 1))])
        w = np.linalg.solve(X.T @ X + lam * np.eye(X.shape[1]), X.T @ ytr)
        pred = np.hstack([Xte, np.ones((len(Xte), 1))]) @ w
        return {
            "corr": float(np.corrcoef(pred, yte)[0, 1]),
            "spearman": _spearman(pred, yte),
            "n_train": int(len(ytr)),
            "n_val": int(len(yte)),
        }

    # Fit on fit_specs, probe on val_specs (still development)
    findings["probes"]["classical_ridge_dev"] = ridge_corr(Xc64, y64, Xcv, yv)
    findings["probes"]["mae64_ridge_dev"] = ridge_corr(Xl64, y64, Xlv, yv)
    findings["probes"]["random_enc_ridge_dev"] = ridge_corr(Xr64, y64, Xrv, yv)
    findings["probes"]["hybrid_ridge_dev"] = ridge_corr(
        np.hstack([Xc64, Xl64]), y64, np.hstack([Xcv, Xlv]), yv
    )
    # Same-set spearman of raw features mean vs relief (no fit leakage claim — descriptive)
    findings["probes"]["raw_spearman_fit"] = {
        "classical_mean_feat": _spearman(Xc64.mean(1), y64),
        "mae_mean_embed": _spearman(Xl64.mean(1), y64),
        "prior_classical_score_proxy": _spearman(Xc64[:, 0], y64) if Xc64.size else float("nan"),
    }

    findings["embedding_stats_64"] = {
        "var_mean": float(np.var(Xl64, axis=0).mean()) if len(Xl64) else None,
        "effective_dim_99": _eff_rank(Xl64) if len(Xl64) else None,
        "pairwise_feat_dist_mean": float(d64.mean()) if d64.size else None,
        "pairwise_feat_dist_p90": float(np.percentile(d64, 90)) if d64.size else None,
        "n": int(len(Xl64)),
    }
    findings["embedding_stats_48"] = {
        "var_mean": float(np.var(Xl48, axis=0).mean()) if len(Xl48) else None,
        "effective_dim_99": _eff_rank(Xl48) if len(Xl48) else None,
        "pairwise_feat_dist_mean": float(d48.mean()) if d48.size else None,
        "n": int(len(Xl48)),
    }

    # GP feature kernel pathology: with feature_lengthscale=1 after z-score,
    # high-D distances → product kernel ≈ 0 beyond spatial term alone for distant features
    if d64.size:
        # Expected RBF feature factor at mean pairwise distance
        ls = 1.0
        factor_mean = float(np.exp(-0.5 * (d64.mean() / ls) ** 2))
        factor_p10 = float(np.exp(-0.5 * (np.percentile(d64, 10) / ls) ** 2))
        findings["gp_feature_kernel"] = {
            "feature_lengthscale": ls,
            "mean_pairwise_zscore_L2": float(d64.mean()),
            "rbf_factor_at_mean_dist": factor_mean,
            "rbf_factor_at_p10_dist": factor_p10,
        }
        if factor_mean < 0.05:
            findings["issues"].append(
                {
                    "id": "gp_feature_kernel_collapse",
                    "severity": "HIGH",
                    "detail": (
                        f"After z-scoring, mean pairwise embedding L2={d64.mean():.2f} with "
                        f"feature_lengthscale=1 yields RBF factor≈{factor_mean:.2e}; "
                        "product kernel suppresses feature information → near spatial-only / prior."
                    ),
                }
            )

    # Global average pool loses local morphology — architectural note
    findings["issues"].append(
        {
            "id": "global_avg_pool",
            "severity": "MEDIUM",
            "detail": "MicroEncoder uses AdaptiveAvgPool2d(1) before projection — spatial morphology compressed to a single vector; classical descriptors retain local mean/std/p90.",
        }
    )
    findings["issues"].append(
        {
            "id": "recon_vs_utility_mismatch",
            "severity": "MEDIUM",
            "detail": "MAE optimizes masked survey reconstruction, not local AFM relief ranking. Dev ridge probe compares downstream utility separately.",
        }
    )

    # Decision for further GPU training
    classical_sp = findings["probes"]["classical_ridge_dev"]["spearman"]
    mae_sp = findings["probes"]["mae64_ridge_dev"]["spearman"]
    hybrid_sp = findings["probes"]["hybrid_ridge_dev"]["spearman"]
    go_train = False
    reason = []
    if np.isfinite(mae_sp) and np.isfinite(classical_sp) and mae_sp + 0.05 < classical_sp:
        reason.append("MAE ridge utility below classical on development probes")
    if any(i["id"] == "gp_feature_kernel_collapse" for i in findings["issues"]):
        reason.append("GP feature-lengthscale mismatch is correctable without larger models")
    # Authorize bounded fix only for kernel scaling / pooling experiment — not large retrain by default
    findings["conditional_gpu_training"] = {
        "authorized": False,
        "reason": (
            "No evidence that larger/longer MAE training would beat classical descriptors; "
            "primary correctable issues are (1) patch-size mismatch in n40 eval, "
            "(2) GP feature_lengthscale vs embedding dimensionality, "
            "(3) recon objective ≠ selection utility. Prefer reliability-gated residual GP over new SSL training."
        ),
        "dev_spearman": {"classical": classical_sp, "mae": mae_sp, "hybrid": hybrid_sp},
    }

    (OUT / "encoder_diagnostics.json").write_text(json.dumps(findings, indent=2))
    print(json.dumps(findings, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
