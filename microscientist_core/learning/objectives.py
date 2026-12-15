"""Reconstruction objectives for MicroEncoder (image + gradient preserving)."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn.functional as F


def spatial_gradients(x: torch.Tensor) -> torch.Tensor:
    """Finite-difference gradient magnitude per channel. x: (B,C,H,W)."""
    dy = x[:, :, 1:, :] - x[:, :, :-1, :]
    dx = x[:, :, :, 1:] - x[:, :, :, :-1]
    dy = F.pad(dy, (0, 0, 0, 1))
    dx = F.pad(dx, (0, 1, 0, 0))
    return torch.sqrt(dx * dx + dy * dy + 1e-12)


def reconstruction_losses(
    pred: torch.Tensor,
    target: torch.Tensor,
    avail: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
    *,
    grad_weight: float = 0.5,
    masked_only: bool = True,
) -> Dict[str, torch.Tensor]:
    """
    MAE on available channels; optionally only on spatially masked (hidden) pixels.
    Gradient-preserving term encourages structure recovery.
    """
    if avail.dim() == 2:
        avail = avail[:, :, None, None]
    avail_b = avail.expand_as(pred)
    if mask is None:
        spatial = torch.ones(pred.size(0), 1, pred.size(2), pred.size(3), device=pred.device, dtype=pred.dtype)
    else:
        spatial = mask
    if masked_only:
        # Train on hidden locations (1-mask) where modality available
        w = avail_b * (1.0 - spatial)
    else:
        w = avail_b
    denom = w.sum().clamp_min(1.0)
    mae = ((pred - target).abs() * w).sum() / denom
    gp = spatial_gradients(pred)
    gt = spatial_gradients(target)
    # Align weight spatial size
    if w.shape[-2:] != gp.shape[-2:]:
        w_g = F.interpolate(w, size=gp.shape[-2:], mode="nearest")
    else:
        w_g = w
    g_denom = w_g.sum().clamp_min(1.0)
    grad_mae = ((gp - gt).abs() * w_g).sum() / g_denom
    total = mae + grad_weight * grad_mae
    return {"loss": total, "mae": mae.detach(), "grad_mae": grad_mae.detach()}


def make_spatial_mask(batch: int, h: int, w: int, ratio: float, device, generator=None) -> torch.Tensor:
    """Blocky MAE mask: 1=visible, 0=masked. ratio = fraction masked."""
    # Patch grid masking for stability
    block = max(4, min(h, w) // 8)
    gh, gw = (h + block - 1) // block, (w + block - 1) // block
    noise = torch.rand(batch, 1, gh, gw, device=device, generator=generator)
    keep = (noise > ratio).float()
    mask = F.interpolate(keep, size=(h, w), mode="nearest")
    return mask
