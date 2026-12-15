"""Approved public synthetic specimens (synthetic_world_v2 demo seeds 9001–9006).

Same generator, seed, geometry and channel maps are used for preview, planner
targets, adaptive investigation and Claude tools. Not sponsor data.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from microscientist_core.adaptive.synthetic_world_v2 import GeneratorConfig, SyntheticSpecimen

# Catalog IDs match studio/web/public/demo/catalog.json / generate_public_demo_assets.py.
# synthetic_demo is the stable alias for synth_relief (legacy API + UI default).
APPROVED_SPECIMENS: List[Dict[str, Any]] = [
    {
        "id": "synthetic_demo",
        "catalog_id": "synth_relief",
        "seed": 9001,
        "scenario": "standard",
        "label": "Surface relief (synthetic)",
        "theme": "surface_relief",
        "has_bsd": True,
        "has_afm": True,
    },
    {
        "id": "synth_composition",
        "catalog_id": "synth_composition",
        "seed": 9002,
        "scenario": "composition_dominant",
        "label": "Composition-dominated (synthetic)",
        "theme": "composition",
        "has_bsd": True,
        "has_afm": True,
    },
    {
        "id": "synth_mixed",
        "catalog_id": "synth_mixed",
        "seed": 9003,
        "scenario": "multi_scale",
        "label": "Mixed evidence (synthetic)",
        "theme": "mixed",
        "has_bsd": True,
        "has_afm": True,
    },
    {
        "id": "synth_noise",
        "catalog_id": "synth_noise",
        "seed": 9004,
        "scenario": "ood_noise",
        "label": "High detector noise (synthetic)",
        "theme": "high_noise",
        "has_bsd": True,
        "has_afm": True,
    },
    {
        "id": "synth_missing_bsd",
        "catalog_id": "synth_missing_bsd",
        "seed": 9005,
        "scenario": "missing_bsd",
        "label": "Missing BSD (synthetic)",
        "theme": "missing_bsd",
        "has_bsd": False,
        "has_afm": True,
    },
    {
        "id": "synth_partial_afm",
        "catalog_id": "synth_partial_afm",
        "seed": 9006,
        "scenario": "partial_afm",
        "label": "Partial AFM support (synthetic)",
        "theme": "partial_afm",
        "has_bsd": True,
        "has_afm": True,
    },
]

_BY_ID = {s["id"]: s for s in APPROVED_SPECIMENS}
_BY_CATALOG = {s["catalog_id"]: s for s in APPROVED_SPECIMENS}
# Alias catalog id → workspace id used by API/UI
_BY_CATALOG["synth_relief"] = _BY_ID["synthetic_demo"]

SIDE_PX = 24
PITCH_UM = 0.05
CFG = GeneratorConfig(h=256, w=256, pitch_um=PITCH_UM)


def is_synthetic_field(field_id: str) -> bool:
    if not field_id:
        return False
    if field_id in _BY_ID or field_id in _BY_CATALOG:
        return True
    return field_id.startswith("synthetic") or field_id.startswith("synth_")


def resolve_specimen(field_id: str) -> Dict[str, Any]:
    """Resolve API/UI field id to an approved specimen record."""
    if field_id in _BY_ID:
        return _BY_ID[field_id]
    if field_id in _BY_CATALOG:
        return _BY_CATALOG[field_id]
    # Legacy adaptive aliases
    if field_id in ("synthetic_bench",) or field_id.startswith("synthetic_bench_"):
        return _BY_ID["synthetic_demo"]
    raise KeyError(f"Unknown synthetic specimen {field_id!r}")


def specimen_seed(field_id: str) -> int:
    return int(resolve_specimen(field_id)["seed"])


@lru_cache(maxsize=12)
def _cached_maps(seed: int, scenario: str) -> Dict[str, Any]:
    spec = SyntheticSpecimen(seed=seed, scenario=scenario, split="demonstration", cfg=CFG)
    return spec.generate()


def generate_maps(field_id: str = "synthetic_demo") -> Dict[str, Any]:
    meta = resolve_specimen(field_id)
    maps = dict(_cached_maps(int(meta["seed"]), str(meta["scenario"])))
    maps["field_id"] = meta["id"]
    maps["catalog_id"] = meta["catalog_id"]
    maps["label"] = meta["label"]
    maps["theme"] = meta["theme"]
    maps["has_bsd"] = bool(meta["has_bsd"])
    maps["has_afm"] = bool(meta["has_afm"])
    return maps


def synthetic_field_catalog() -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for s in APPROVED_SPECIMENS:
        out.append(
            {
                "id": s["id"],
                "catalog_id": s["catalog_id"],
                "label": s["label"],
                "material": "synthetic",
                "has_bsd": s["has_bsd"],
                "has_afm": s["has_afm"],
                "has_eds_maps": False,
                "eds_quantitative": False,
                "registration": "SYNTHETIC_KNOWN",
                "sync_navigation": False,
                "note": (
                    f"Demo seed {s['seed']} · {s['scenario']} · synthetic_world_v2 — not sponsor data"
                ),
                "pitch_nm_approx": PITCH_UM * 1000.0,
                "window_side_px": SIDE_PX,
                "synthetic": True,
                "available": True,
                "imagery_available": True,
                "measurements_enabled": True,
                "section": "workspace",
                "seed": s["seed"],
                "scenario": s["scenario"],
                "theme": s["theme"],
                "provenance": "synthetic_world_v2",
            }
        )
    return out


def synthetic_preview_array(
    channel: str, field_id: str = "synthetic_demo"
) -> Tuple[np.ndarray, Dict[str, Any]]:
    maps = generate_maps(field_id)
    ch = "gmag" if channel == "bsd" else channel
    if ch in ("gmag", "qsum", "ne", "nw", "seq", "sw") and maps.get("gmag") is None:
        raise KeyError(f"synthetic channel {channel} unavailable (missing BSD scenario)")
    if ch not in maps or maps[ch] is None:
        # eds/texture convenience aliases for UI
        if ch == "eds":
            arr = np.clip(maps["se"] * 0.6 + 0.2 * (np.arange(maps["se"].shape[1])[None, :] / maps["se"].shape[1]), 0, 1)
        elif ch == "texture":
            from scipy import ndimage as ndi

            arr = (maps["se"] - ndi.uniform_filter(maps["se"], size=7, mode="nearest")) ** 2
        elif ch == "se_grad":
            gy, gx = np.gradient(maps["se"])
            arr = np.hypot(gx, gy)
        else:
            raise KeyError(f"synthetic channel {channel} unavailable")
    else:
        arr = np.asarray(maps[ch], dtype=float)
    meta = {
        "channel": channel,
        "field_id": maps["field_id"],
        "catalog_id": maps["catalog_id"],
        "seed": maps["seed"],
        "scenario": maps["scenario"],
        "registration": "SYNTHETIC_KNOWN",
        "pitch_y_um": PITCH_UM,
        "pitch_x_um": PITCH_UM,
        "native_row_offset": 0,
        "displayed_shape_yx": list(arr.shape),
        "native_shape_yx": list(arr.shape),
        "width_um": arr.shape[1] * PITCH_UM,
        "height_um": arr.shape[0] * PITCH_UM,
        "origin_x_um": 0.0,
        "origin_y_um": 0.0,
        "synthetic": True,
        "not_certified_alignment": False,
        "note": "Synthetic demo — not Quantum Design / FusionScope data",
        "provenance": "synthetic_world_v2",
    }
    return arr, meta


def _feature_centers(maps: Dict[str, Any], n: int = 3) -> List[Tuple[int, int]]:
    """Deterministic high-relief centers from SE (or slope) for planner targets."""
    se = np.asarray(maps["se"], dtype=float)
    # Prefer local maxima of a lightly smoothed SE magnitude
    from scipy import ndimage as ndi

    sm = ndi.gaussian_filter(se, sigma=2.0)
    # Suppress borders
    border = 20
    sm[:border, :] = -np.inf
    sm[-border:, :] = -np.inf
    sm[:, :border] = -np.inf
    sm[:, -border:] = -np.inf
    flat = sm.ravel()
    order = np.argsort(flat)[::-1]
    centers: List[Tuple[int, int]] = []
    h, w = se.shape
    min_dist2 = (SIDE_PX * 1.2) ** 2
    for idx in order:
        y, x = divmod(int(idx), w)
        if not np.isfinite(sm[y, x]):
            continue
        if any((y - cy) ** 2 + (x - cx) ** 2 < min_dist2 for cy, cx in centers):
            continue
        centers.append((y, x))
        if len(centers) >= n:
            break
    if not centers:
        centers = [(h // 2, w // 2)]
    return centers


def synthetic_targets(field_id: str = "synthetic_demo", policy: Optional[str] = None) -> List[dict]:
    maps = generate_maps(field_id)
    fid = maps["field_id"]
    centers = _feature_centers(maps)
    half = SIDE_PX // 2
    policies = (
        [policy]
        if policy
        else (
            "B1_se_contrast",
            "B4_se_contrast",
            "M2_reliability_fusion",
            "B5_bsd_diffmag",
            "M1_quadrant_evidence",
            "B0_random_seed",
            "B2_se_gradient",
        )
    )
    # Skip BSD policies when BSD unavailable
    if not maps.get("has_bsd"):
        policies = [p for p in policies if p and "bsd" not in p.lower() and p not in ("M1_quadrant_evidence", "M2_reliability_fusion")]
    rows: List[dict] = []
    for pol in policies:
        if not pol:
            continue
        for i, (y, x) in enumerate(centers, start=1):
            r0, c0 = y - half, x - half
            rows.append(
                {
                    "field": fid,
                    "policy": pol,
                    "rank": str(i),
                    "y": str(y),
                    "x": str(x),
                    "r0": str(r0),
                    "c0": str(c0),
                    "r1": str(r0 + SIDE_PX),
                    "c1": str(c0 + SIDE_PX),
                    "r0_local": str(r0),
                    "c0_local": str(c0),
                    "r1_local": str(r0 + SIDE_PX),
                    "c1_local": str(c0 + SIDE_PX),
                    "side_px": str(SIDE_PX),
                    "score": str(1.0 / i),
                    "region_id": f"{fid}:{pol}:r{i}",
                    "synthetic": "true",
                    "seed": str(maps["seed"]),
                    "scenario": str(maps["scenario"]),
                }
            )
    return rows


def synthetic_recommendations(field_id: str = "synthetic_demo") -> List[dict]:
    out: List[dict] = []
    for t in synthetic_targets(field_id):
        out.append(
            {
                "region_id": t["region_id"],
                "field": t["field"],
                "policy": t["policy"],
                "rank": int(t["rank"]),
                "recommended_measurement": "AFM",
                "reliability_state": "SYNTHETIC",
                "reason": "Synthetic high-relief feature center",
                "potential_scientific_explanation": "Demo only — not sponsor-dataset evidence",
                "evidence_values": {"se_contrast": float(t["score"]), "gmag": float(t["score"])},
                "provenance": f"synthetic_world_v2:seed={t['seed']}:scenario={t['scenario']}",
                "limitations": "Synthetic specimen; metrics separate from FusionScope results",
                "stage_coordinates_um": {
                    "stage_x_um": float(t["x"]) * PITCH_UM,
                    "stage_y_um": float(t["y"]) * PITCH_UM,
                },
                "window": {
                    "r0": int(t["r0"]),
                    "c0": int(t["c0"]),
                    "r1": int(t["r1"]),
                    "c1": int(t["c1"]),
                    "side_px": int(t["side_px"]),
                    "center_yx": [int(t["y"]), int(t["x"])],
                },
            }
        )
    return out


def adaptive_arrays(field_id: str = "synthetic_demo") -> Dict[str, Any]:
    """Arrays + geometry for AdaptiveInvestigation — identical to preview source."""
    maps = generate_maps(field_id)
    gmag = maps.get("gmag")
    qsum = maps.get("qsum")
    return {
        "field_id": maps["field_id"],
        "se": np.asarray(maps["se"], dtype=float),
        "afm": np.asarray(maps["afm"], dtype=float),
        "gmag": None if gmag is None else np.asarray(gmag, dtype=float),
        "qsum": None if qsum is None else np.asarray(qsum, dtype=float),
        "pitch_um": PITCH_UM,
        "side": SIDE_PX,
        "seed": int(maps["seed"]),
        "scenario": str(maps["scenario"]),
        "label": f"SYNTHETIC_DEMO:{maps['catalog_id']}:seed={maps['seed']}",
    }
