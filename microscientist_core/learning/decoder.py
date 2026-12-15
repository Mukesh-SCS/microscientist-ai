"""Lightweight decoder for MicroEncoder reconstruction."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class UpBlock(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.up = nn.ConvTranspose2d(cin, cout, 2, stride=2)
        self.conv = nn.Sequential(
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = self.up(x)
        if skip is not None:
            if x.shape[-2:] != skip.shape[-2:]:
                x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
            x = x + skip
        return self.conv(x)


class MicroDecoder(nn.Module):
    """Decode embedding (+ optional encoder skips) to survey channels at target HxW."""

    def __init__(
        self,
        out_channels: int = 5,
        embed_dim: int = 64,
        base: int = 32,
        use_skip: bool = True,
    ):
        super().__init__()
        self.use_skip = use_skip
        self.base = base
        self.fc = nn.Linear(embed_dim, base * 8 * 4 * 4)
        self.up1 = UpBlock(base * 8, base * 4)
        self.up2 = UpBlock(base * 4, base * 2)
        self.up3 = UpBlock(base * 2, base)
        self.up4 = UpBlock(base, base)
        self.head = nn.Conv2d(base, out_channels, 1)
        self.skip_proj3 = nn.Conv2d(base * 4, base * 4, 1) if use_skip else None
        self.skip_proj2 = nn.Conv2d(base * 2, base * 2, 1) if use_skip else None
        self.skip_proj1 = nn.Conv2d(base, base, 1) if use_skip else None

    def forward(
        self,
        z: torch.Tensor,
        feats: Optional[dict] = None,
        out_size: Optional[tuple] = None,
    ) -> torch.Tensor:
        b = z.size(0)
        h = self.fc(z).view(b, self.base * 8, 4, 4)
        s3 = self.skip_proj3(feats["h3"]) if (feats is not None and self.skip_proj3 is not None) else None
        h = self.up1(h, s3)
        s2 = self.skip_proj2(feats["h2"]) if (feats is not None and self.skip_proj2 is not None) else None
        h = self.up2(h, s2)
        s1 = self.skip_proj1(feats["h1"]) if (feats is not None and self.skip_proj1 is not None) else None
        h = self.up3(h, s1)
        h = self.up4(h, None)
        out = self.head(h)
        if out_size is not None and out.shape[-2:] != out_size:
            out = F.interpolate(out, size=out_size, mode="bilinear", align_corners=False)
        return out
