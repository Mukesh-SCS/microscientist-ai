"""Public connected deployment profile: detect dataset availability at startup."""
from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple

from microscientist_core.config import PROJECT_ROOT, package_root


def _probe_real(field_id: str) -> Tuple[bool, str]:
    material = {"brass_eval": "brass", "polymer_fine": "polymer", "wire_60um": "wire"}.get(field_id)
    if not material:
        return False, "unknown_field"
    try:
        root = package_root(material)
        # Require at least one file under the package to count as mounted
        if not any(root.rglob("*")):
            return False, "empty_package"
        return True, "mounted"
    except FileNotFoundError:
        return False, "not_mounted"
    except Exception as exc:  # noqa: BLE001
        return False, f"probe_error:{type(exc).__name__}"


@lru_cache(maxsize=1)
def dataset_availability() -> Dict[str, Any]:
    """Cached once per process — call refresh_dataset_availability() after mount changes."""
    real = {}
    for fid in ("brass_eval", "polymer_fine", "wire_60um"):
        ok, reason = _probe_real(fid)
        real[fid] = {"available": ok, "reason": reason, "imagery_available": ok}
    any_real = any(v["available"] for v in real.values())
    syn_ok = True  # generator always available (CPU)
    profile = os.environ.get("MICROSCIENTIST_DEPLOYMENT_PROFILE", "").strip().lower()
    if not profile:
        # Auto: public connected when no sponsor packages; local_full when any real data present
        profile = "local_full" if any_real else "public_connected"
    # Public connected (Render): always default the workspace to synthetic even if a
    # developer accidentally mounted private data in the image (should not happen).
    if profile in ("public_connected", "public", "render"):
        default_field = "synthetic_demo"
        # Keep real fields marked unavailable for workspace measurement on public profile
        # unless explicitly MICROSCIENTIST_ALLOW_REAL_ON_PUBLIC=1 (local override only).
        if os.environ.get("MICROSCIENTIST_ALLOW_REAL_ON_PUBLIC", "").strip().lower() not in ("1", "true"):
            for fid in real:
                if real[fid]["available"]:
                    real[fid] = {
                        "available": False,
                        "reason": "hidden_on_public_connected_profile",
                        "imagery_available": False,
                        "mounted_but_withheld": True,
                    }
            any_real = False
    else:
        default_field = "brass_eval" if real["brass_eval"]["available"] else "synthetic_demo"
    default_policy = "M2_reliability_fusion"
    return {
        "profile": profile,
        "any_real_imagery": any_real,
        "real_fields": real,
        "synthetic_available": syn_ok,
        "default_field_id": default_field,
        "default_policy_id": default_policy,
        "sponsor_data_in_public_release": False,
        "note": (
            "Public connected deployments default to approved synthetic specimens. "
            "Real FusionScope packages are never substituted with synthetic imagery."
        ),
    }


def refresh_dataset_availability() -> Dict[str, Any]:
    dataset_availability.cache_clear()
    return dataset_availability()


def real_field_records() -> List[Dict[str, Any]]:
    from studio.api.naming import FIELD_DISPLAY

    avail = dataset_availability()["real_fields"]
    specs = [
        {
            "id": "brass_eval",
            "label": FIELD_DISPLAY["brass_eval"],
            "material": "brass",
            "has_bsd": True,
            "has_eds_maps": True,
            "eds_quantitative": False,
            "registration": "LIMITED",
            "sync_navigation": False,
            "note": "Nominal stage only · not certified registration",
            "pitch_nm_approx": 27.87,
            "window_side_px": 50,
            "research_result_field": True,
        },
        {
            "id": "polymer_fine",
            "label": FIELD_DISPLAY["polymer_fine"],
            "material": "polymer",
            "has_bsd": True,
            "has_eds_maps": True,
            "eds_quantitative": False,
            "registration": "LIMITED",
            "sync_navigation": False,
            "note": "SE/BSD origin offset · BSD fusion LIMITED",
            "pitch_nm_approx": 40.0,
            "window_side_px": 50,
            "research_result_field": True,
        },
        {
            "id": "wire_60um",
            "label": FIELD_DISPLAY["wire_60um"],
            "material": "wire",
            "has_bsd": False,
            "has_eds_maps": True,
            "eds_quantitative": False,
            "registration": "LIMITED",
            "sync_navigation": False,
            "note": "No BSD · Multimodal Evidence Fusion uses SEM-only maps",
            "pitch_nm_approx": 15.0,
            "window_side_px": 200,
            "research_result_field": True,
        },
    ]
    out: List[Dict[str, Any]] = []
    for s in specs:
        st = avail[s["id"]]
        available = bool(st["available"])
        row = dict(s)
        row["available"] = available
        row["imagery_available"] = available
        row["measurements_enabled"] = available
        row["synthetic"] = False
        row["section"] = "research_results"
        row["unavailable_reason"] = None if available else (
            "Private sponsor imagery is not mounted on this deployment. "
            "Frozen evaluation tables remain under Research Results; live microscopy is disabled."
        )
        out.append(row)
    return out
