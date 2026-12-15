#!/usr/bin/env python3
"""Representation evaluation — reconstruction metrics + embedding diagnostics.

Does NOT treat low reconstruction error as scientific discovery evidence.
Downstream selection utility is reported separately by the factorial benchmark.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "experiments" / "representation_learning" / "eval"


def _effective_rank(z: np.ndarray, thresh: float = 0.99) -> float:
    z = z - z.mean(0, keepdims=True)
    s = np.linalg.svd(z, compute_uv=False)
    s2 = s**2
    if s2.sum() <= 0:
        return 0.0
    c = np.cumsum(s2) / s2.sum()
    return float(np.searchsorted(c, thresh) + 1)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        from microscientist_core.learning.embeddings import load_encoder_checkpoint, random_init_encoder
        from microscientist_core.learning.objectives import make_spatial_mask, reconstruction_losses
        from microscientist_core.learning.dataset import SurveyPatchDataset, stacks_from_synthetic, spatial_blocks
        from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen, load_protocol
    except Exception as exc:  # noqa: BLE001
        (OUT / "STATUS.json").write_text(json.dumps({"status": "SKIPPED", "reason": str(exc)}))
        return 0

    proto_path = ROOT / "experiments" / "representation_learning" / "microencoder" / "protocol" / "protocol_freeze.json"
    if not proto_path.is_file():
        (OUT / "STATUS.json").write_text(json.dumps({"status": "WAITING_FOR_TRAINING"}))
        return 0

    proto = load_protocol(proto_path)
    worlds = [
        SyntheticSpecimen(seed=s["seed"], scenario=s["scenario"], split="development").generate()
        for s in proto["development"][:12]
    ]
    stacks = stacks_from_synthetic(worlds)
    h, w = stacks[0]["se"].shape
    blocks = spatial_blocks(h, w, guard_px=24, seed=0)
    val_ds = SurveyPatchDataset(stacks, patch_px=64, stride=64, blocks=blocks["val"], channel_dropout_p=0.0, seed=2)

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    results = []

    def eval_ckpt(label: str, model, stats):
        model = model.to(device).eval()
        maes, grads, embs = [], [], []
        with torch.no_grad():
            for i in range(min(len(val_ds), 128)):
                batch = val_ds[i]
                x = batch["x"][None].to(device)
                avail = batch["avail"][None].to(device)
                mask = make_spatial_mask(1, 64, 64, 0.5, device)
                out = model(x, avail, mask)
                recon = out["recon"]
                if recon.shape[-2:] != x.shape[-2:]:
                    recon = torch.nn.functional.interpolate(recon, size=x.shape[-2:], mode="bilinear", align_corners=False)
                losses = reconstruction_losses(recon, x, avail, mask, masked_only=True)
                maes.append(float(losses["mae"].cpu()))
                grads.append(float(losses["grad_mae"].cpu()))
                embs.append(out["embedding"].squeeze(0).cpu().numpy())
        Z = np.stack(embs)
        # Noise stability: perturb SE and measure embedding cosine
        cos = []
        for i in range(min(32, len(val_ds))):
            batch = val_ds[i]
            x = batch["x"][None].to(device)
            avail = batch["avail"][None].to(device)
            with torch.no_grad():
                z0 = model.encode(x, avail)
                xn = x.clone()
                xn[:, 0] = xn[:, 0] + 0.05 * torch.randn_like(xn[:, 0])
                z1 = model.encode(xn, avail)
                cos.append(float(torch.nn.functional.cosine_similarity(z0, z1).cpu()))
        return {
            "label": label,
            "val_mae": float(np.mean(maes)),
            "val_grad_mae": float(np.mean(grads)),
            "embed_var_mean": float(np.var(Z, axis=0).mean()),
            "effective_dim_99": _effective_rank(Z),
            "noise_cosine_mean": float(np.mean(cos)),
            "n": len(maes),
            "note": "Reconstruction quality ≠ scientific discovery; see factorial for utility",
        }

    # Random init
    rnd = random_init_encoder(seed=0)
    results.append(eval_ckpt("random_init", rnd, val_ds.stats))

    mae_ckpt = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
    ae_ckpt = ROOT / "experiments" / "representation_learning" / "microencoder" / "ae" / "best_seed2.pt"
    se_ckpt = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae_se" / "best_seed0.pt"
    for path, label in ((mae_ckpt, "masked_ae"), (ae_ckpt, "standard_ae"), (se_ckpt, "mae_se_only")):
        if path.is_file():
            loaded = load_encoder_checkpoint(path, device=device)
            results.append(eval_ckpt(label, loaded["model"], loaded["meta"].get("channel_stats", {})))

    # Classical descriptor baseline variance on same patches (not learned)
    classical = []
    for i in range(min(len(val_ds), 128)):
        classical.append(val_ds[i]["x"].numpy().reshape(-1)[::64])  # subsampled classical proxy
    C = np.stack(classical)
    results.append(
        {
            "label": "classical_descriptor_proxy",
            "val_mae": None,
            "embed_var_mean": float(np.var(C, axis=0).mean()),
            "effective_dim_99": _effective_rank(C),
            "note": "Classical feature proxy for collapse comparison only",
        }
    )

    (OUT / "representation_metrics.json").write_text(json.dumps(results, indent=2))
    (OUT / "STATUS.json").write_text(json.dumps({"status": "COMPLETE", "n": len(results)}, indent=2))
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
