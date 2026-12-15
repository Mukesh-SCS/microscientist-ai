"""Train MicroEncoder (masked or standard reconstruction)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import SurveyPatchDataset, config_hash
from .encoder import MicroAutoEncoder, count_parameters
from .objectives import make_spatial_mask, reconstruction_losses


@dataclass
class TrainConfig:
    patch_px: int = 64
    embed_dim: int = 64
    base: int = 32
    in_channels: int = 5
    mask_ratio: float = 0.5
    masked: bool = True
    lr: float = 3e-4
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10
    grad_weight: float = 0.5
    seed: int = 0
    device: str = "cuda:0"
    use_amp: bool = True
    channel_dropout_p: float = 0.15
    se_only: bool = False
    num_workers: int = 2
    label: str = "synthetic_pretrain"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def train_microencoder(
    train_ds: SurveyPatchDataset,
    val_ds: SurveyPatchDataset,
    out_dir: Path,
    cfg: TrainConfig,
) -> Dict[str, Any]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(cfg.seed)
    device = cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"
        cfg.use_amp = False

    model = MicroAutoEncoder(
        in_channels=cfg.in_channels,
        embed_dim=cfg.embed_dim,
        base=cfg.base,
        use_skip=True,
    ).to(device)
    n_params = count_parameters(model)
    if n_params > 5_000_000:
        raise RuntimeError(f"Parameter count {n_params} exceeds 5M budget")

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    amp_on = bool(cfg.use_amp and str(device).startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=amp_on)
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=len(train_ds) >= cfg.batch_size,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)

    history: List[dict] = []
    best_val = float("inf")
    best_path = out_dir / f"best_seed{cfg.seed}.pt"
    bad = 0
    t0 = time.time()
    peak_mem = 0.0

    cfg_dict = asdict(cfg)
    cfg_dict["param_count"] = n_params
    cfg_dict["config_hash"] = config_hash(cfg_dict)
    (out_dir / f"config_seed{cfg.seed}.json").write_text(json.dumps(cfg_dict, indent=2))

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        tr_losses = []
        for batch in train_loader:
            x = batch["x"].to(device)
            avail = batch["avail"].to(device)
            if cfg.se_only:
                avail = avail.clone()
                avail[:, 1:] = 0
            mask = make_spatial_mask(x.size(0), x.size(2), x.size(3), cfg.mask_ratio if cfg.masked else 0.0, device)
            if not cfg.masked:
                mask = torch.ones_like(mask)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=amp_on):
                out = model(x, avail, mask)
                # Decoder may emit smaller spatial — match target
                recon = out["recon"]
                if recon.shape[-2:] != x.shape[-2:]:
                    recon = torch.nn.functional.interpolate(recon, size=x.shape[-2:], mode="bilinear", align_corners=False)
                losses = reconstruction_losses(
                    recon, x, avail, mask, grad_weight=cfg.grad_weight, masked_only=cfg.masked
                )
            scaler.scale(losses["loss"]).backward()
            scaler.step(opt)
            scaler.update()
            tr_losses.append(float(losses["loss"].detach().cpu()))

        model.eval()
        va_mae, va_grad, va_loss = [], [], []
        with torch.no_grad():
            for batch in val_loader:
                x = batch["x"].to(device)
                avail = batch["avail"].to(device)
                if cfg.se_only:
                    avail = avail.clone()
                    avail[:, 1:] = 0
                mask = make_spatial_mask(x.size(0), x.size(2), x.size(3), cfg.mask_ratio if cfg.masked else 0.0, device)
                if not cfg.masked:
                    mask = torch.ones_like(mask)
                with torch.amp.autocast("cuda", enabled=amp_on):
                    out = model(x, avail, mask)
                    recon = out["recon"]
                    if recon.shape[-2:] != x.shape[-2:]:
                        recon = torch.nn.functional.interpolate(recon, size=x.shape[-2:], mode="bilinear", align_corners=False)
                    losses = reconstruction_losses(
                        recon, x, avail, mask, grad_weight=cfg.grad_weight, masked_only=cfg.masked
                    )
                va_loss.append(float(losses["loss"].cpu()))
                va_mae.append(float(losses["mae"].cpu()))
                va_grad.append(float(losses["grad_mae"].cpu()))

        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(tr_losses)) if tr_losses else float("nan"),
            "val_loss": float(np.mean(va_loss)) if va_loss else float("nan"),
            "val_mae": float(np.mean(va_mae)) if va_mae else float("nan"),
            "val_grad_mae": float(np.mean(va_grad)) if va_grad else float("nan"),
        }
        history.append(row)
        if device.startswith("cuda"):
            peak_mem = max(peak_mem, torch.cuda.max_memory_allocated(device) / (1024**2))

        if row["val_loss"] < best_val - 1e-5:
            best_val = row["val_loss"]
            bad = 0
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": cfg_dict,
                    "meta": {
                        "best_val_loss": best_val,
                        "epoch": epoch,
                        "channel_stats": {k: list(v) for k, v in train_ds.stats.items()},
                        "label": cfg.label,
                    },
                    "history": history,
                },
                best_path,
            )
        else:
            bad += 1
            if bad >= cfg.patience:
                break

    duration = time.time() - t0
    summary = {
        "seed": cfg.seed,
        "device": device,
        "param_count": n_params,
        "best_val_loss": best_val,
        "epochs_ran": len(history),
        "duration_s": round(duration, 2),
        "peak_gpu_mem_mb": round(peak_mem, 1),
        "checkpoint": str(best_path),
        "config_hash": cfg_dict["config_hash"],
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "masked": cfg.masked,
        "label": cfg.label,
    }
    (out_dir / f"summary_seed{cfg.seed}.json").write_text(json.dumps(summary, indent=2))
    (out_dir / f"history_seed{cfg.seed}.json").write_text(json.dumps(history, indent=2))
    return summary
