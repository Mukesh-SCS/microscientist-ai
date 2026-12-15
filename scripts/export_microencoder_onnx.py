#!/usr/bin/env python3
"""Export synthetic-trained MicroEncoder MAE to ONNX for public browser demo.

Does not retrain. Uses frozen checkpoint best_seed0.pt.
Writes encoder + reconstruction ONNX models and model_config.json under
studio/web/public/models/. Verifies PyTorch vs ONNX numerical agreement.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microscientist_core.learning.dataset import CHANNEL_NAMES  # noqa: E402
from microscientist_core.learning.embeddings import load_encoder_checkpoint  # noqa: E402
from microscientist_core.learning.encoder import MicroAutoEncoder  # noqa: E402

CKPT = ROOT / "experiments" / "representation_learning" / "microencoder" / "mae" / "best_seed0.pt"
OUT = ROOT / "studio" / "web" / "public" / "models"
VERIFY_DIR = ROOT / "experiments" / "representation_learning" / "microencoder" / "onnx_export"


class EncoderONNX(nn.Module):
    """ONNX wrapper: normalized survey x + availability → embedding."""

    def __init__(self, model: MicroAutoEncoder):
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
        # x: (B, C, H, W), avail: (B, C)
        return self.model.encode(x, avail)


class ReconstructionONNX(nn.Module):
    """ONNX wrapper: x, avail, spatial mask → recon + embedding."""

    def __init__(self, model: MicroAutoEncoder):
        super().__init__()
        self.model = model

    def forward(
        self, x: torch.Tensor, avail: torch.Tensor, mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out = self.model.forward(x, avail, mask)
        return out["recon"], out["embedding"]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _export(model: nn.Module, path: Path, args: Tuple[torch.Tensor, ...], input_names, output_names) -> None:
    model.eval()
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        model,
        args,
        str(path),
        input_names=list(input_names),
        output_names=list(output_names),
        dynamic_axes={
            **{n: {0: "batch"} for n in input_names},
            **{n: {0: "batch"} for n in output_names},
        },
        opset_version=17,
        do_constant_folding=True,
    )


def _ort_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def verify_agreement(
    pt_model: MicroAutoEncoder,
    encoder_onnx: Path,
    recon_onnx: Path,
    *,
    patch_px: int,
    in_channels: int,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> Dict[str, Any]:
    rng = np.random.default_rng(42)
    B = 4
    x = torch.from_numpy(rng.standard_normal((B, in_channels, patch_px, patch_px)).astype(np.float32))
    avail = torch.ones(B, in_channels, dtype=torch.float32)
    avail[1, 1:] = 0.0  # missing BSD specimen
    mask = torch.ones(B, 1, patch_px, patch_px, dtype=torch.float32)
    mask[2, :, 8:40, 8:40] = 0.0  # MAE hole

    with torch.no_grad():
        z_pt = pt_model.encode(x, avail).numpy()
        out_pt = pt_model.forward(x, avail, mask)
        recon_pt = out_pt["recon"].numpy()
        z2_pt = out_pt["embedding"].numpy()

    enc = _ort_session(encoder_onnx)
    z_ort = enc.run(None, {"x": x.numpy(), "avail": avail.numpy()})[0]
    rec = _ort_session(recon_onnx)
    recon_ort, z_rec_ort = rec.run(None, {"x": x.numpy(), "avail": avail.numpy(), "mask": mask.numpy()})

    enc_max = float(np.max(np.abs(z_pt - z_ort)))
    enc_mean = float(np.mean(np.abs(z_pt - z_ort)))
    recon_max = float(np.max(np.abs(recon_pt - recon_ort)))
    recon_mean = float(np.mean(np.abs(recon_pt - recon_ort)))
    emb_max = float(np.max(np.abs(z2_pt - z_rec_ort)))

    enc_ok = bool(np.allclose(z_pt, z_ort, rtol=rtol, atol=atol))
    recon_ok = bool(np.allclose(recon_pt, recon_ort, rtol=rtol, atol=atol * 10))
    emb_ok = bool(np.allclose(z2_pt, z_rec_ort, rtol=rtol, atol=atol))

    return {
        "encoder_allclose": enc_ok,
        "reconstruction_allclose": recon_ok,
        "embedding_from_recon_allclose": emb_ok,
        "encoder_max_abs_diff": enc_max,
        "encoder_mean_abs_diff": enc_mean,
        "recon_max_abs_diff": recon_max,
        "recon_mean_abs_diff": recon_mean,
        "embedding_max_abs_diff": emb_max,
        "rtol": rtol,
        "atol": atol,
        "n_dev_batches": B,
        "pass": enc_ok and recon_ok and emb_ok,
    }


def main() -> int:
    if not CKPT.is_file():
        print(f"Missing checkpoint: {CKPT}", file=sys.stderr)
        return 1

    loaded = load_encoder_checkpoint(CKPT, device="cpu")
    model: MicroAutoEncoder = loaded["model"]
    cfg = dict(loaded["config"])
    meta = dict(loaded["meta"])
    stats = meta.get("channel_stats") or {}
    patch_px = int(cfg.get("patch_px", 64))
    in_ch = int(cfg.get("in_channels", 5))
    embed_dim = int(cfg.get("embed_dim", 64))

    OUT.mkdir(parents=True, exist_ok=True)
    VERIFY_DIR.mkdir(parents=True, exist_ok=True)

    enc_path = OUT / "microencoder_encoder.onnx"
    recon_path = OUT / "microencoder_recon.onnx"

    dummy_x = torch.zeros(1, in_ch, patch_px, patch_px)
    dummy_a = torch.ones(1, in_ch)
    dummy_m = torch.ones(1, 1, patch_px, patch_px)

    _export(
        EncoderONNX(model),
        enc_path,
        (dummy_x, dummy_a),
        ("x", "avail"),
        ("embedding",),
    )
    _export(
        ReconstructionONNX(model),
        recon_path,
        (dummy_x, dummy_a, dummy_m),
        ("x", "avail", "mask"),
        ("recon", "embedding"),
    )

    ckpt_hash = sha256_file(CKPT)
    enc_hash = sha256_file(enc_path)
    recon_hash = sha256_file(recon_path)

    verification = verify_agreement(model, enc_path, recon_path, patch_px=patch_px, in_channels=in_ch)
    (VERIFY_DIR / "pytorch_vs_onnx.json").write_text(json.dumps(verification, indent=2))

    config: Dict[str, Any] = {
        "name": "MicroEncoder MAE (synthetic development pretrain)",
        "scientific_status": "EXPERIMENTAL_RESEARCH_MODEL",
        "claim": "Do not claim learned embeddings outperform classical descriptors. Negative factorial result retained.",
        "architecture": {
            "type": "MicroAutoEncoder",
            "encoder": "MicroEncoder CNN + AdaptiveAvgPool + Linear",
            "decoder": "MicroDecoder with skip connections",
            "param_count": int(cfg.get("param_count", 2846597)),
            "base": int(cfg.get("base", 32)),
            "embed_dim": embed_dim,
            "in_channels": in_ch,
            "use_skip": True,
            "masked_pretrain": True,
            "mask_ratio": float(cfg.get("mask_ratio", 0.5)),
        },
        "input": {
            "patch_px": patch_px,
            "physical_um_at_0p05": patch_px * 0.05,
            "channel_order": list(CHANNEL_NAMES),
            "x_shape": [1, in_ch, patch_px, patch_px],
            "avail_shape": [1, in_ch],
            "mask_shape": [1, 1, patch_px, patch_px],
            "dtype": "float32",
            "missing_modality": "Set avail[c]=0 and zero the corresponding channel plane",
            "normalization": {
                "method": "robust median / (1.4826*MAD), clip [-5, 5]",
                "channel_stats": {k: {"median": float(v[0]), "scale": float(v[1])} for k, v in stats.items()},
            },
        },
        "outputs": {
            "encoder": {"embedding": [1, embed_dim]},
            "reconstruction": {"recon": [1, in_ch, patch_px, patch_px], "embedding": [1, embed_dim]},
        },
        "files": {
            "encoder_onnx": "microencoder_encoder.onnx",
            "reconstruction_onnx": "microencoder_recon.onnx",
            "encoder_bytes": enc_path.stat().st_size,
            "reconstruction_bytes": recon_path.stat().st_size,
        },
        "hashes": {
            "checkpoint_sha256": ckpt_hash,
            "encoder_onnx_sha256": enc_hash,
            "reconstruction_onnx_sha256": recon_hash,
        },
        "source_checkpoint": str(CKPT.relative_to(ROOT)),
        "limitations": [
            "Trained on synthetic development only — not sponsor microscopy",
            "Reconstruction objective ≠ AFM-relief ranking utility",
            "Factorial n=100: learned embeddings underperform classical descriptors",
            "Browser ONNX is experimental inference for demonstration",
            "Public model weights are downloadable; not a security boundary",
        ],
        "verification": verification,
        "redistribution": "APPROVED_SYNTHETIC_PUBLIC_DEMO",
    }
    (OUT / "model_config.json").write_text(json.dumps(config, indent=2))
    (VERIFY_DIR / "model_config.json").write_text(json.dumps(config, indent=2))

    print(json.dumps({
        "encoder_mb": round(enc_path.stat().st_size / 1e6, 3),
        "recon_mb": round(recon_path.stat().st_size / 1e6, 3),
        "verification_pass": verification["pass"],
        "encoder_max_abs_diff": verification["encoder_max_abs_diff"],
        "recon_max_abs_diff": verification["recon_max_abs_diff"],
        "out": str(OUT),
    }, indent=2))
    return 0 if verification["pass"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
