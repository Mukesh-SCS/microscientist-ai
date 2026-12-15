"""Expanded deterministic synthetic microscopy generator (v2).

Assumptions — simplified simulator, not a physical instrument model:
- Separate latent height and compositional fields.
- SE ≈ noisy transform of slope + composition offset.
- BSD quadrants from signed slopes (+ gain/noise).
- Scenarios include weak survey–AFM association, missing BSD, partial AFM,
  coordinate perturbations, multi-scale features.
Synthetic success does not establish real-instrument performance.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


SCENARIOS = (
    "standard",
    "weak_association",
    "missing_bsd",
    "partial_afm",
    "coord_shift",
    "multi_scale",
    "composition_dominant",
    "ood_noise",
)


@dataclass(frozen=True)
class GeneratorConfig:
    h: int = 256
    w: int = 256
    pitch_um: float = 0.05
    version: str = "synthetic_world_v2"


@dataclass
class SyntheticSpecimen:
    seed: int
    scenario: str
    split: str  # development | test
    cfg: GeneratorConfig = GeneratorConfig()

    def generate(self) -> Dict[str, np.ndarray]:
        rng = np.random.default_rng(self.seed)
        h, w = self.cfg.h, self.cfg.w
        yy, xx = np.mgrid[0:h, 0:w]
        pitch = self.cfg.pitch_um

        # Latent height: bumps + ridges + roughness
        height = 0.02 * rng.normal(size=(h, w))
        n_bumps = 5 if self.scenario != "multi_scale" else 9
        for _ in range(n_bumps):
            cy = int(rng.integers(20, h - 20))
            cx = int(rng.integers(20, w - 20))
            amp = float(rng.uniform(0.5, 1.8))
            rad = float(rng.uniform(6, 22 if self.scenario == "multi_scale" else 16))
            height += amp * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * rad**2))
        # Ridge
        if self.scenario in ("standard", "multi_scale", "partial_afm"):
            ang = float(rng.uniform(0, np.pi))
            ridge = np.exp(-((np.cos(ang) * (yy - h / 2) + np.sin(ang) * (xx - w / 2)) ** 2) / (2 * 4**2))
            height += 0.9 * ridge

        # Compositional domains (independent of height unless composition_dominant)
        comp = ((xx > w * float(rng.uniform(0.4, 0.6))) ^ (yy < h * float(rng.uniform(0.35, 0.55)))).astype(float)

        gy, gx = np.gradient(height, pitch, pitch)
        slope = np.hypot(gx, gy)
        s95 = float(np.percentile(slope, 95) + 1e-8)

        noise = 0.04
        if self.scenario == "ood_noise":
            noise = 0.12
        se = 0.2 + 0.85 * (slope / s95) + 0.2 * comp
        if self.scenario == "weak_association":
            # Decouple SE from topography: shuffle blocks of slope signal
            se = 0.25 + 0.7 * comp + noise * rng.normal(size=(h, w))
        elif self.scenario == "composition_dominant":
            se = 0.15 + 0.9 * comp + 0.15 * (slope / s95) + noise * rng.normal(size=(h, w))
        else:
            se = se + noise * rng.normal(size=(h, w))

        gx_n, gy_n = gx / s95, gy / s95
        base = 0.35 + 0.45 * (slope / s95)
        gain = float(rng.uniform(0.85, 1.15))
        ne = gain * (base + 0.25 * gx_n + 0.25 * gy_n)
        nw = gain * (base - 0.25 * gx_n + 0.25 * gy_n)
        seq = gain * (base + 0.25 * gx_n - 0.25 * gy_n)
        sw = gain * (base - 0.25 * gx_n - 0.25 * gy_n)
        qn = (0.05 if self.scenario != "ood_noise" else 0.15) * rng.normal(size=(h, w))
        ne, nw, seq, sw = ne + qn, nw + qn, seq + qn, sw + qn
        gmag = np.hypot((ne + seq) - (nw + sw), (ne + nw) - (seq + sw))
        qsum = ne + nw + seq + sw

        if self.scenario == "missing_bsd":
            ne = nw = seq = sw = gmag = qsum = None  # type: ignore

        afm = height.copy()
        if self.scenario == "partial_afm":
            for _ in range(3):
                cy = int(rng.integers(15, h - 15))
                cx = int(rng.integers(15, w - 15))
                rad = int(rng.integers(12, 22))
                afm = afm.astype(float)
                afm[(yy - cy) ** 2 + (xx - cx) ** 2 <= rad**2] = np.nan
        if self.scenario == "coord_shift":
            dy, dx = int(rng.integers(-3, 4)), int(rng.integers(-3, 4))
            afm = np.roll(np.roll(afm.astype(float), dy, 0), dx, 1)
            if dy > 0:
                afm[:dy, :] = np.nan
            elif dy < 0:
                afm[dy:, :] = np.nan
            if dx > 0:
                afm[:, :dx] = np.nan
            elif dx < 0:
                afm[:, dx:] = np.nan

        out: Dict[str, Any] = {
            "se": se.astype(float),
            "afm": afm.astype(float),
            "height": height.astype(float),
            "slope": slope.astype(float),
            "comp": comp.astype(float),
            "scenario": self.scenario,
            "seed": self.seed,
            "split": self.split,
            "pitch_um": pitch,
        }
        if ne is not None:
            out.update(
                {
                    "ne": ne.astype(float),
                    "nw": nw.astype(float),
                    "seq": seq.astype(float),
                    "sw": sw.astype(float),
                    "gmag": gmag.astype(float),
                    "qsum": qsum.astype(float),
                }
            )
        else:
            out["gmag"] = None
            out["qsum"] = None
        return out


def freeze_protocol(out_dir: Path, *, n_dev: int = 30, n_test: int = 100) -> Dict[str, Any]:
    """Freeze generator, seed sets, and evaluation protocol BEFORE test execution."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg = GeneratorConfig()
    # Development seeds 1..n_dev; test seeds 1000..1000+n_test-1
    # Assign scenarios round-robin; OOD reserved mostly for test
    dev_seeds = list(range(1, n_dev + 1))
    test_seeds = list(range(1000, 1000 + n_test))
    dev_specs = []
    for i, s in enumerate(dev_seeds):
        scen = SCENARIOS[i % (len(SCENARIOS) - 1)]  # exclude ood_noise from pure round-robin base
        if i % 7 == 6:
            scen = "ood_noise"
        dev_specs.append({"seed": s, "scenario": scen, "split": "development"})
    test_specs = []
    for i, s in enumerate(test_seeds):
        # Include OOD and composition_dominant more in test
        scen = SCENARIOS[i % len(SCENARIOS)]
        test_specs.append({"seed": s, "scenario": scen, "split": "test"})
    protocol = {
        "generator": asdict(cfg),
        "assumptions": [
            "Separate latent height and composition",
            "SE/BSD simplified detector responses",
            "Independent development/test seeds",
            "Synthetic ≠ real-instrument performance",
        ],
        "n_development": n_dev,
        "n_test": n_test,
        "development": dev_specs,
        "test": test_specs,
        "budget_K": 5,
        "primary_metric": "top_decile_afm_gradient_coverage_at_K5",
        "online_reward": "local_afm_relief_on_valid_pixels_only",
    }
    blob = json.dumps(protocol, sort_keys=True).encode()
    protocol["protocol_sha256"] = hashlib.sha256(blob).hexdigest()
    path = out_dir / "protocol_freeze.json"
    path.write_text(json.dumps(protocol, indent=2))
    return protocol


def load_protocol(path: Path) -> dict:
    return json.loads(Path(path).read_text())
