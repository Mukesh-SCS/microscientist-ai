"""MicroEncoder unit tests (CPU)."""
from __future__ import annotations

import numpy as np
import pytest

from microscientist_core.adaptive.session import MicroAdaptiveSession
from microscientist_core.adaptive.features import generate_candidates
from microscientist_core.adaptive.surrogate import SurrogateConfig
from microscientist_core.adaptive.synthetic_world_v2 import SyntheticSpecimen


def test_param_count_under_5m():
    pytest.importorskip("torch")
    from microscientist_core.learning.encoder import MicroAutoEncoder, count_parameters

    m = MicroAutoEncoder()
    assert count_parameters(m) < 5_000_000


def test_forward_shapes():
    torch = pytest.importorskip("torch")
    from microscientist_core.learning.encoder import MicroAutoEncoder
    from microscientist_core.learning.objectives import make_spatial_mask

    m = MicroAutoEncoder()
    x = torch.randn(2, 5, 64, 64)
    a = torch.ones(2, 5)
    mask = make_spatial_mask(2, 64, 64, 0.5, "cpu")
    out = m(x, a, mask)
    assert out["recon"].shape == x.shape
    assert out["embedding"].shape == (2, 64)


def test_loss_masked():
    torch = pytest.importorskip("torch")
    from microscientist_core.learning.objectives import make_spatial_mask, reconstruction_losses

    x = torch.randn(2, 5, 32, 32)
    pred = x + 0.1
    a = torch.ones(2, 5)
    mask = make_spatial_mask(2, 32, 32, 0.5, "cpu")
    losses = reconstruction_losses(pred, x, a, mask, masked_only=True)
    assert torch.isfinite(losses["loss"])


def test_microadaptive_lock_reveal():
    maps = SyntheticSpecimen(seed=3, scenario="standard", split="development").generate()
    cands = generate_candidates(
        se=maps["se"], gmag=maps["gmag"], qsum=maps["qsum"], side=24, pitch_y_um=0.05, pitch_x_um=0.05, stride=16, field_id="t"
    )
    sess = MicroAdaptiveSession(
        field_id="t",
        se=maps["se"],
        afm=maps["afm"],
        pitch_y_um=0.05,
        pitch_x_um=0.05,
        candidates=cands,
        side=24,
        budget_k=2,
        surrogate_cfg=SurrogateConfig(seed=3),
        label="TEST",
    )
    sess.start_investigation()
    assert sess.reveal_recorded_observation()["status"] == "WITHHELD"
    sess.propose_next_measurement()
    sess.lock_measurement()
    out = sess.reveal_recorded_observation()
    assert out["status"] == "ok"
    assert out["image_bytes_returned"] is False
