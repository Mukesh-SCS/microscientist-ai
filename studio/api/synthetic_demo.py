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
    if ch == "eds":
        # EDS is unavailable on synthetic specimens — never fabricate a preview image
        raise KeyError("synthetic channel eds unavailable (EDS not provided on synthetic_world_v2 demos)")
    if ch not in maps or maps[ch] is None:
        if ch == "texture":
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


_POLICY_ALIASES = {
    "B0_random_seed": "B0_random",
    "B4_se_contrast": "B1_se_contrast",
}


def _normalize_policy(policy: str) -> str:
    return _POLICY_ALIASES.get(policy, policy)


def _quadrants_from_maps(maps: Dict[str, Any]) -> Optional[Dict[str, np.ndarray]]:
    if maps.get("gmag") is None or maps.get("ne") is None:
        return None
    return {
        "ne": np.asarray(maps["ne"], dtype=float),
        "nw": np.asarray(maps["nw"], dtype=float),
        "se": np.asarray(maps["seq"], dtype=float),
        "sw": np.asarray(maps["sw"], dtype=float),
    }


def select_synthetic_windows(
    field_id: str,
    policy: str,
    *,
    k: int = 5,
) -> Dict[str, Any]:
    """Run the real scientific select_topk / policy maps on the approved synthetic specimen."""
    from microscientist_core.policies import build_policy_maps
    from microscientist_core.selection import select_topk

    maps = generate_maps(field_id)
    fid = maps["field_id"]
    seed = int(maps["seed"])
    pol = _normalize_policy(policy)
    requested_k = max(1, int(k))
    quads = _quadrants_from_maps(maps)
    has_bsd = quads is not None
    score_maps = build_policy_maps(np.asarray(maps["se"], dtype=float), quads)

    bsd_only = {"B4_bsd_sum", "B5_bsd_diffmag", "M1_quadrant_evidence"}
    if pol in bsd_only and not has_bsd:
        return {
            "field": fid,
            "policy": pol,
            "status": "unavailable",
            "reason": (
                "BSD unavailable — BSD-only policy blocked. "
                "Use SEM-only methods (B1–B3) or M2_reliability_fusion (documented SEM-only fallback)."
            ),
            "windows": [],
            "requested_K": requested_k,
            "eligible_targets": 0,
            "selected_targets": 0,
            "completed_observations": 0,
            "seed": seed,
            "scenario": maps["scenario"],
            "has_bsd": False,
            "sem_only_fallback": "M2_reliability_fusion uses SE contrast/gradient/texture when BSD is absent",
        }

    if pol == "B0_random":
        wins = select_topk(
            np.asarray(maps["se"], dtype=float),
            k=requested_k,
            side=SIDE_PX,
            allowed_rows=None,
            seed=seed,
            random_policy=True,
        )
        score_note = "random"
    elif pol not in score_maps:
        return {
            "field": fid,
            "policy": pol,
            "status": "unavailable",
            "reason": f"Policy {pol} has no score map for this specimen",
            "windows": [],
            "requested_K": requested_k,
            "eligible_targets": 0,
            "selected_targets": 0,
            "completed_observations": 0,
            "seed": seed,
            "scenario": maps["scenario"],
            "has_bsd": has_bsd,
        }
    else:
        wins = select_topk(
            score_maps[pol],
            k=requested_k,
            side=SIDE_PX,
            allowed_rows=None,
            seed=seed,
            random_policy=False,
        )
        score_note = pol

    # Do not invent an exact eligible-target census from selected capacity alone
    selected_n = len(wins)
    rows = []
    for w in wins:
        rank = int(w["rank"])
        y, x = int(w["y"]), int(w["x"])
        r0, c0, r1, c1 = int(w["r0"]), int(w["c0"]), int(w["r1"]), int(w["c1"])
        center_evidence: Dict[str, float] = {}
        window_evidence: Dict[str, float] = {}
        for key, arr in score_maps.items():
            if arr is None:
                continue
            if 0 <= y < arr.shape[0] and 0 <= x < arr.shape[1]:
                v = arr[y, x]
                if np.isfinite(v):
                    center_evidence[key] = float(v)
            patch = arr[r0:r1, c0:c1]
            if patch.size:
                m = float(np.nanmean(patch))
                if np.isfinite(m):
                    window_evidence[key] = m
        # Pixel-center stage coordinates (µm): origin at (0,0), centers at (col+0.5)*pitch
        stage_x_um = (x + 0.5) * PITCH_UM
        stage_y_um = (y + 0.5) * PITCH_UM
        rows.append(
            {
                "field": fid,
                "policy": pol,
                "rank": str(rank),
                "y": str(y),
                "x": str(x),
                "r0": str(r0),
                "c0": str(c0),
                "r1": str(r1),
                "c1": str(c1),
                "r0_local": str(r0),
                "c0_local": str(c0),
                "r1_local": str(r1),
                "c1_local": str(c1),
                "side_px": str(SIDE_PX),
                "score": str(float(w["score"])),
                "region_id": f"{fid}:{pol}:r{rank}",
                "synthetic": "true",
                "seed": str(seed),
                "scenario": str(maps["scenario"]),
                "permitted_evidence": score_note,
                "evidence_values": center_evidence,
                "center_pixel_evidence": center_evidence,
                "window_aggregated_evidence": window_evidence,
                "evidence_kind": "center_pixel_primary; window_mean_secondary",
                "coordinate_convention": "pixel_center",
                "stage_x_um": str(stage_x_um),
                "stage_y_um": str(stage_y_um),
                "requested_budget": str(requested_k),
                "realized_in_policy": str(selected_n),
                "afm_reference": (
                    "Held-out synthetic AFM relief for offline replay after lock+reveal — "
                    "not a live instrument observation"
                ),
            }
        )
    return {
        "field": fid,
        "policy": pol,
        "status": "ok" if rows else "unavailable",
        "windows": rows,
        "requested_K": requested_k,
        "eligible_targets": None,
        "eligible_targets_note": (
            "Exact eligible-window census is not reported; selected_targets is the realized Top-K "
            "after spatial suppression on the scientific score map."
        ),
        "selected_targets": selected_n,
        "completed_observations": 0,
        "seed": seed,
        "scenario": maps["scenario"],
        "has_bsd": has_bsd,
        "score_maps_available": sorted(score_maps.keys()),
        "coordinate_convention": "pixel_center",
        "pitch_um": PITCH_UM,
    }


def synthetic_targets(field_id: str = "synthetic_demo", policy: Optional[str] = None) -> List[dict]:
    """Scientific policy selection on synthetic_world_v2 arrays (not rank-fabricated scores)."""
    default_policies = (
        "B0_random",
        "B1_se_contrast",
        "B2_se_gradient",
        "B3_se_texture",
        "B4_bsd_sum",
        "B5_bsd_diffmag",
        "M1_quadrant_evidence",
        "M2_reliability_fusion",
    )
    policies = [_normalize_policy(policy)] if policy else list(default_policies)
    rows: List[dict] = []
    for pol in policies:
        result = select_synthetic_windows(field_id, pol, k=5)
        rows.extend(result["windows"])
    return rows


def synthetic_recommendations(field_id: str = "synthetic_demo", policy: Optional[str] = None) -> List[dict]:
    out: List[dict] = []
    targets = synthetic_targets(field_id, policy=policy)
    for t in targets:
        ev = t.get("evidence_values") or {}
        # Prefer true map evidence; never invent from rank
        evidence_values = {k: float(v) for k, v in ev.items()} if isinstance(ev, dict) else {}
        if not evidence_values and t.get("score") is not None:
            evidence_values = {"policy_score": float(t["score"])}
        out.append(
            {
                "region_id": t["region_id"],
                "field": t["field"],
                "policy": t["policy"],
                "rank": int(t["rank"]),
                "recommended_measurement": "AFM",
                "reliability_state": "SYNTHETIC_KNOWN",
                "reason": f"Selected by scientific policy {t['policy']} on synthetic_world_v2",
                "potential_scientific_explanation": (
                    "Demonstration specimen with known synthetic geometry — not FusionScope evidence"
                ),
                "evidence_values": evidence_values,
                "provenance": f"synthetic_world_v2:seed={t['seed']}:scenario={t['scenario']}:policy={t['policy']}",
                "limitations": (
                    "Synthetic specimen; interactive targets are not frozen factorial results; "
                    "metrics separate from FusionScope RESULTS.md"
                ),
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
