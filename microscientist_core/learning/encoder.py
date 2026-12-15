"""Lightweight multichannel encoder for microscopy survey patches."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters() if p.requires_grad))


class ConvBlock(nn.Module):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class MicroEncoder(nn.Module):
    """Compact CNN encoder → global embedding (target < 5M params with decoder)."""

    def __init__(
        self,
        in_channels: int = 5,
        embed_dim: int = 64,
        base: int = 32,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.embed_dim = embed_dim
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.GELU(),
        )
        self.stage1 = ConvBlock(base, base)
        self.down1 = nn.Conv2d(base, base * 2, 3, stride=2, padding=1)
        self.stage2 = ConvBlock(base * 2, base * 2)
        self.down2 = nn.Conv2d(base * 2, base * 4, 3, stride=2, padding=1)
        self.stage3 = ConvBlock(base * 4, base * 4)
        self.down3 = nn.Conv2d(base * 4, base * 8, 3, stride=2, padding=1)
        self.stage4 = ConvBlock(base * 8, base * 8)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.proj = nn.Linear(base * 8, embed_dim)

    def forward_features(self, x: torch.Tensor) -> dict:
        h0 = self.stem(x)
        h1 = self.stage1(h0)
        h2 = self.stage2(self.down1(h1))
        h3 = self.stage3(self.down2(h2))
        h4 = self.stage4(self.down3(h3))
        return {"h1": h1, "h2": h2, "h3": h3, "h4": h4}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.forward_features(x)
        z = self.pool(feats["h4"]).flatten(1)
        return self.proj(z)


class MicroAutoEncoder(nn.Module):
    """Encoder + decoder with optional channel-presence mask concatenation."""

    def __init__(
        self,
        in_channels: int = 5,
        embed_dim: int = 64,
        base: int = 32,
        use_skip: bool = True,
    ):
        super().__init__()
        from .decoder import MicroDecoder

        # +in_channels for explicit missing-modality masks concatenated
        self.encoder = MicroEncoder(in_channels * 2, embed_dim=embed_dim, base=base)
        self.decoder = MicroDecoder(
            out_channels=in_channels,
            embed_dim=embed_dim,
            base=base,
            use_skip=use_skip,
        )
        self.in_channels = in_channels
        self.embed_dim = embed_dim

    def encode(self, x: torch.Tensor, avail: torch.Tensor) -> torch.Tensor:
        if avail.dim() == 2:
            avail = avail[:, :, None, None]
        avail_map = avail if avail.shape[-2:] == x.shape[-2:] else avail.expand(-1, -1, x.size(2), x.size(3))
        inp = torch.cat([x * avail_map, avail_map], dim=1)
        return self.encoder(inp)

    def forward(
        self,
        x: torch.Tensor,
        avail: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> dict:
        """
        x: (B,C,H,W) normalized survey channels
        avail: (B,C,1,1) or (B,C,H,W) modality availability (1=present)
        mask: (B,1,H,W) spatial mask where 1 = visible (unmasked) for MAE
        """
        if avail.dim() == 2:
            avail = avail[:, :, None, None]
        if mask is None:
            mask = torch.ones(x.size(0), 1, x.size(2), x.size(3), device=x.device, dtype=x.dtype)
        avail_map = avail if avail.shape[-2:] == x.shape[-2:] else avail.expand(-1, -1, x.size(2), x.size(3))
        visible = x * avail_map * mask
        inp = torch.cat([visible, avail_map], dim=1)
        feats = self.encoder.forward_features(inp)
        z = self.encoder.pool(feats["h4"]).flatten(1)
        z = self.encoder.proj(z)
        recon = self.decoder(
            z,
            feats if self.decoder.use_skip else None,
            out_size=(x.size(2), x.size(3)),
        )
        return {"recon": recon, "embedding": z, "feats": feats}
