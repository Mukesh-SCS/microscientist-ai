"""Embedding extraction and checkpoint loading for MicroEncoder."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch

from .dataset import CHANNEL_NAMES, normalize_channel
from .encoder import MicroAutoEncoder, MicroEncoder, count_parameters


def load_encoder_checkpoint(path: Path, device: str = "cpu") -> Dict[str, Any]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = ckpt.get("config", {})
    model = MicroAutoEncoder(
        in_channels=cfg.get("in_channels", 5),
        embed_dim=cfg.get("embed_dim", 64),
        base=cfg.get("base", 32),
        use_skip=cfg.get("use_skip", True),
    )
    model.load_state_dict(ckpt["model"])
    model.to(device)
    model.eval()
    return {"model": model, "config": cfg, "meta": ckpt.get("meta", {}), "path": str(path)}


class EmbeddingExtractor:
    """Extract region embeddings from survey stacks (no AFM)."""

    def __init__(self, model: MicroAutoEncoder, stats: Dict[str, tuple], device: str = "cpu", se_only: bool = False):
        self.model = model.to(device).eval()
        self.stats = stats
        self.device = device
        self.se_only = se_only
        self.patch_px = int(getattr(model, "patch_px", 64) or 64)

    @torch.no_grad()
    def embed_patch(self, stack: Dict[str, np.ndarray], r0: int, c0: int, patch_px: Optional[int] = None) -> np.ndarray:
        p = patch_px or self.patch_px
        chans = []
        avail = []
        for name in CHANNEL_NAMES:
            arr = stack.get(name)
            if arr is None or self.se_only and name != "se":
                chans.append(np.zeros((p, p), np.float32))
                avail.append(0.0 if name != "se" else (1.0 if stack.get("se") is not None else 0.0))
                continue
            patch = arr[r0 : r0 + p, c0 : c0 + p].astype(np.float32)
            if patch.shape != (p, p) or not np.isfinite(patch).any():
                chans.append(np.zeros((p, p), np.float32))
                avail.append(0.0)
                continue
            med, scale = self.stats.get(name, (0.0, 1.0))
            fill = float(np.nanmedian(patch[np.isfinite(patch)]))
            patch = np.nan_to_num(patch, nan=fill)
            chans.append(normalize_channel(patch, med, scale))
            avail.append(1.0)
        if self.se_only:
            avail = [avail[0]] + [0.0] * (len(CHANNEL_NAMES) - 1)
        x = torch.from_numpy(np.stack(chans)[None]).to(self.device)
        a = torch.tensor(avail, dtype=torch.float32, device=self.device)[None]
        z = self.model.encode(x, a)
        return z.squeeze(0).cpu().numpy().astype(np.float32)

    def embed_candidates(
        self,
        stack: Dict[str, np.ndarray],
        centers: Sequence[tuple],
        patch_px: int,
    ) -> np.ndarray:
        half = patch_px // 2
        embs = []
        for cy, cx in centers:
            r0, c0 = int(cy) - half, int(cx) - half
            embs.append(self.embed_patch(stack, r0, c0, patch_px))
        return np.stack(embs, axis=0) if embs else np.zeros((0, self.model.embed_dim), np.float32)


def random_init_encoder(in_channels: int = 5, embed_dim: int = 64, seed: int = 0) -> MicroAutoEncoder:
    torch.manual_seed(seed)
    return MicroAutoEncoder(in_channels=in_channels, embed_dim=embed_dim)
