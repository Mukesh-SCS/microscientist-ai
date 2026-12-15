#!/usr/bin/env python3
"""Train MicroEncoder on synthetic development specimens (explicit pretrain).

Uses GPU 0 for primary masked AE; optional second seed on GPU 1.
Does not use AFM/EDS/evaluation imagery as supervision.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch

from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen, freeze_protocol
from microscientist_core.learning.dataset import SurveyPatchDataset, stacks_from_synthetic, spatial_blocks
from microscientist_core.learning.train import TrainConfig, train_microencoder

OUT = ROOT / "experiments" / "representation_learning" / "microencoder"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(parents=True, exist_ok=True)
    proto = freeze_protocol(OUT / "protocol", n_dev=30, n_test=100)
    # Development specimens only for training
    worlds = []
    for spec in proto["development"]:
        worlds.append(SyntheticSpecimen(seed=spec["seed"], scenario=spec["scenario"], split="development").generate())
    stacks = stacks_from_synthetic(worlds)
    # Spatial blocks on first stack geometry
    h, w = stacks[0]["se"].shape
    blocks = spatial_blocks(h, w, n_train=3, n_val=1, guard_px=24, seed=0)

    # Physical patch audit
    pitch = 0.05
    audit = {
        "patch_64_um": 64 * pitch,
        "patch_128_um": 128 * pitch,
        "note": "Pixel size ≠ physical structure across real materials; synthetic pitch fixed at 0.05 µm",
        "materials_synthetic": "synthetic_v2_only",
    }
    (OUT / "patch_physical_audit.json").write_text(json.dumps(audit, indent=2))

    cuda = torch.cuda.is_available()
    n_gpu = torch.cuda.device_count() if cuda else 0
    hw = {
        "cuda": cuda,
        "n_gpu": n_gpu,
        "devices": [torch.cuda.get_device_name(i) for i in range(n_gpu)] if cuda else [],
        "torch": torch.__version__,
    }
    (OUT / "hardware.json").write_text(json.dumps(hw, indent=2))
    print(json.dumps(hw, indent=2))

    if not cuda:
        (OUT / "STATUS.json").write_text(json.dumps({"status": "STOPPED_NO_GPU", "hardware": hw}, indent=2))
        print("No GPU — training stopped")
        return 1

    # Specimen-level split + spatial guard bands (prevents train/val patch overlap)
    n_tr = max(1, int(0.8 * len(stacks)))
    train_stacks, val_stacks = stacks[:n_tr], stacks[n_tr:]
    train_ds = SurveyPatchDataset(
        train_stacks, patch_px=64, stride=32, blocks=blocks["train"], channel_dropout_p=0.15, seed=0
    )
    val_ds = SurveyPatchDataset(
        val_stacks, patch_px=64, stride=32, blocks=blocks["val"], channel_dropout_p=0.0, seed=1
    )
    if len(train_ds) == 0 or len(val_ds) == 0:
        # Fallback: full-field patches with specimen split only
        train_ds = SurveyPatchDataset(train_stacks, patch_px=64, stride=32, channel_dropout_p=0.15, seed=0)
        val_ds = SurveyPatchDataset(val_stacks, patch_px=64, stride=32, channel_dropout_p=0.0, seed=1)
    print(json.dumps({"n_train_patches": len(train_ds), "n_val_patches": len(val_ds)}))
    # Persist channel stats
    (OUT / "channel_stats.json").write_text(json.dumps({k: list(v) for k, v in train_ds.stats.items()}, indent=2))

    summaries = []
    # Seed 0 on GPU 0 — masked AE
    cfg0 = TrainConfig(
        seed=0,
        device="cuda:0",
        masked=True,
        mask_ratio=0.5,
        max_epochs=40,
        patience=8,
        batch_size=64,
        label="synthetic_pretrain_mae",
    )
    summaries.append(train_microencoder(train_ds, val_ds, OUT / "mae", cfg0))

    # Seed 1 on GPU 1 if available — independent MAE seed; else GPU 0
    device1 = "cuda:1" if n_gpu > 1 else "cuda:0"
    cfg1 = TrainConfig(
        seed=1,
        device=device1,
        masked=True,
        mask_ratio=0.5,
        max_epochs=40,
        patience=8,
        batch_size=64,
        label="synthetic_pretrain_mae",
    )
    summaries.append(train_microencoder(train_ds, val_ds, OUT / "mae", cfg1))

    # Seed 2 — standard (non-masked) reconstruction ablation on GPU 1/0
    cfg2 = TrainConfig(
        seed=2,
        device=device1,
        masked=False,
        mask_ratio=0.0,
        max_epochs=40,
        patience=8,
        batch_size=64,
        label="synthetic_pretrain_ae",
    )
    summaries.append(train_microencoder(train_ds, val_ds, OUT / "ae", cfg2))

    # SE-only masked on GPU 0
    train_se = SurveyPatchDataset(
        train_stacks, patch_px=64, stride=32, blocks=blocks["train"], channel_dropout_p=0.0, force_se=True, seed=0
    )
    val_se = SurveyPatchDataset(
        val_stacks, patch_px=64, stride=32, blocks=blocks["val"], channel_dropout_p=0.0, force_se=True, seed=1
    )
    if len(train_se) == 0:
        train_se = SurveyPatchDataset(train_stacks, patch_px=64, stride=32, channel_dropout_p=0.0, force_se=True, seed=0)
        val_se = SurveyPatchDataset(val_stacks, patch_px=64, stride=32, channel_dropout_p=0.0, force_se=True, seed=1)
    cfg_se = TrainConfig(
        seed=0,
        device="cuda:0",
        masked=True,
        se_only=True,
        max_epochs=30,
        patience=8,
        label="synthetic_pretrain_mae_se_only",
    )
    summaries.append(train_microencoder(train_se, val_se, OUT / "mae_se", cfg_se))

    (OUT / "training_summaries.json").write_text(json.dumps(summaries, indent=2))
    (OUT / "STATUS.json").write_text(
        json.dumps({"status": "COMPLETE", "n_runs": len(summaries), "protocol_sha256": proto["protocol_sha256"]}, indent=2)
    )
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
