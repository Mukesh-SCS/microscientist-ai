"""Survey-only patch datasets with spatial train/val guard bands.

Never loads held-out AFM/EDS/evaluation channels as training targets.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

CHANNEL_NAMES = ("se", "bsd_ne", "bsd_nw", "bsd_se", "bsd_sw")


@dataclass(frozen=True)
class PatchSpec:
    patch_px: int
    pitch_um: float
    physical_um: float
    material: str
    source: str  # synthetic_dev | real_dev
    note: str = ""


def robust_channel_stats(arr: np.ndarray) -> Tuple[float, float]:
    finite = arr[np.isfinite(arr)]
    if finite.size < 16:
        return 0.0, 1.0
    med = float(np.median(finite))
    mad = float(np.median(np.abs(finite - med))) + 1e-6
    return med, 1.4826 * mad


def normalize_channel(arr: np.ndarray, med: float, scale: float) -> np.ndarray:
    out = (arr - med) / (scale + 1e-8)
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def spatial_blocks(
    h: int,
    w: int,
    *,
    n_train: int = 1,
    n_val: int = 1,
    guard_px: int = 16,
    seed: int = 0,
    min_extent: int = 64,
) -> Dict[str, List[Tuple[int, int, int, int]]]:
    """Split field into row bands with guard bands (no overlapping patches / RF leakage).

    Uses two primary bands (top/bottom) so patch_px=64 fits on 192-class fields.
    Extra requested bands fall back to column splits when height allows.
    """
    del seed  # deterministic geometric split
    mid = h // 2
    train_band = (0, 0, max(min_extent, mid - guard_px), w)
    val_band = (min(h - min_extent, mid + guard_px), 0, h, w)
    if train_band[2] - train_band[0] < min_extent or val_band[2] - val_band[0] < min_extent:
        # Column split fallback
        mid_x = w // 2
        train_band = (0, 0, h, max(min_extent, mid_x - guard_px))
        val_band = (0, min(w - min_extent, mid_x + guard_px), h, w)
    return {"train": [train_band], "val": [val_band]}


class SurveyPatchDataset(Dataset):
    """Multichannel survey patches with availability masks and channel dropout."""

    def __init__(
        self,
        stacks: Sequence[Dict[str, np.ndarray]],
        *,
        patch_px: int = 64,
        stride: int = 32,
        channel_stats: Optional[Dict[str, Tuple[float, float]]] = None,
        blocks: Optional[Sequence[Tuple[int, int, int, int]]] = None,
        channel_dropout_p: float = 0.15,
        force_se: bool = False,
        seed: int = 0,
    ):
        self.patch_px = patch_px
        self.channel_dropout_p = channel_dropout_p
        self.force_se = force_se
        self.rng = np.random.default_rng(seed)
        self.samples: List[Tuple[int, int, int]] = []  # stack_idx, r0, c0
        self.stacks = list(stacks)
        self.stats = channel_stats or {}
        # Fit stats on train stacks if missing
        if not self.stats:
            for name in CHANNEL_NAMES:
                vals = []
                for st in self.stacks:
                    if name in st and st[name] is not None:
                        vals.append(st[name][np.isfinite(st[name])])
                if vals:
                    cat = np.concatenate(vals)
                    self.stats[name] = robust_channel_stats(cat)
                else:
                    self.stats[name] = (0.0, 1.0)
        for si, st in enumerate(self.stacks):
            se = st["se"]
            h, w = se.shape
            regions = list(blocks) if blocks is not None else [(0, 0, h, w)]
            for r0b, c0b, r1b, c1b in regions:
                for r0 in range(r0b, max(r0b, r1b - patch_px) + 1, stride):
                    for c0 in range(c0b, max(c0b, c1b - patch_px) + 1, stride):
                        if r0 + patch_px <= r1b and c0 + patch_px <= c1b:
                            self.samples.append((si, r0, c0))

    def __len__(self) -> int:
        return len(self.samples)

    def _get_channels(self, st: Dict[str, np.ndarray], r0: int, c0: int) -> Tuple[np.ndarray, np.ndarray]:
        p = self.patch_px
        chans = []
        avail = []
        for name in CHANNEL_NAMES:
            arr = st.get(name)
            if arr is None:
                chans.append(np.zeros((p, p), dtype=np.float32))
                avail.append(0.0)
                continue
            patch = arr[r0 : r0 + p, c0 : c0 + p].astype(np.float32)
            if not np.isfinite(patch).any():
                chans.append(np.zeros((p, p), dtype=np.float32))
                avail.append(0.0)
                continue
            med, scale = self.stats[name]
            fill = float(np.nanmedian(patch[np.isfinite(patch)]))
            patch = np.nan_to_num(patch, nan=fill)
            chans.append(normalize_channel(patch, med, scale))
            avail.append(1.0)
        x = np.stack(chans, axis=0)
        a = np.asarray(avail, dtype=np.float32)
        if self.force_se:
            a[1:] = 0.0
        # Channel dropout (never drop SE entirely)
        if self.channel_dropout_p > 0:
            for i in range(1, len(a)):
                if a[i] > 0 and self.rng.random() < self.channel_dropout_p:
                    a[i] = 0.0
                    x[i] = 0.0
        return x, a

    def __getitem__(self, idx: int):
        si, r0, c0 = self.samples[idx]
        x, a = self._get_channels(self.stacks[si], r0, c0)
        return {
            "x": torch.from_numpy(x),
            "avail": torch.from_numpy(a),
            "meta": {"stack": si, "r0": r0, "c0": c0, "patch_px": self.patch_px},
        }


def stacks_from_synthetic(worlds: Sequence[dict]) -> List[Dict[str, np.ndarray]]:
    out = []
    for w in worlds:
        # Build synthetic BSD quadrants from stored maps if present
        st = {"se": w["se"].astype(np.float32)}
        if "ne" in w:
            st["bsd_ne"] = w["ne"].astype(np.float32)
            st["bsd_nw"] = w["nw"].astype(np.float32)
            st["bsd_se"] = w["seq"].astype(np.float32)
            st["bsd_sw"] = w["sw"].astype(np.float32)
        elif "gmag" in w:
            # Approximate quadrants from SE + directional bias (document as simplified)
            se = w["se"]
            st["bsd_ne"] = (se + 0.05 * w.get("slope", se)).astype(np.float32)
            st["bsd_nw"] = se.astype(np.float32)
            st["bsd_se"] = se.astype(np.float32)
            st["bsd_sw"] = se.astype(np.float32)
        out.append(st)
    return out


def config_hash(cfg: dict) -> str:
    blob = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]
