"""Server-side adaptive investigation sessions (lock/reveal enforced)."""
from __future__ import annotations

import os
import time
import threading
from typing import Any, Dict, Optional
from uuid import uuid4

import numpy as np

from microscientist_core.adaptive.gp_planner import AdaptiveGPConfig
from microscientist_core.adaptive.replay import AdaptiveInvestigation
from microscientist_core.coordinates import GridSpec
from studio.api.synthetic_demo import adaptive_arrays, is_synthetic_field, resolve_specimen

_SESSIONS: Dict[str, Dict[str, Any]] = {}
_DISPATCH_LOCK = threading.RLock()
_CREATE_LOCK = threading.Lock()


def _max_sessions() -> int:
    try:
        return max(2, min(64, int(os.environ.get("ADAPTIVE_MAX_SESSIONS", "32"))))
    except ValueError:
        return 32


def _session_ttl_s() -> float:
    try:
        return max(120.0, float(os.environ.get("ADAPTIVE_SESSION_TTL_S", "3600")))
    except ValueError:
        return 3600.0


def _purge_expired() -> None:
    now = time.time()
    ttl = _session_ttl_s()
    dead = [sid for sid, meta in _SESSIONS.items() if now - meta["created"] > ttl]
    for sid in dead:
        _SESSIONS.pop(sid, None)


def _from_synthetic(field_id: str = "synthetic_demo", budget_k: int = 5) -> AdaptiveInvestigation:
    """Use the same synthetic_world_v2 maps as preview / planner (approved demo seeds)."""
    arrays = adaptive_arrays(field_id)
    pitch = float(arrays["pitch_um"])
    se = arrays["se"]
    h, w = se.shape
    side = int(arrays["side"])
    seed = int(arrays["seed"])
    grid = GridSpec((h, w), 0.0, 0.0, w * pitch, h * pitch)
    return AdaptiveInvestigation(
        field_id=arrays["field_id"],
        se=se,
        afm=arrays["afm"],
        gmag=arrays["gmag"],
        qsum=arrays["qsum"],
        pitch_y_um=pitch,
        pitch_x_um=pitch,
        side=side,
        budget_k=budget_k,
        stride=max(4, side // 2),
        config=AdaptiveGPConfig(seed=seed),
        label=arrays["label"],
        survey_grid=grid,
        afm_native=arrays["afm"],
        afm_grid=grid,
        physical_window_um=side * pitch,
    )


def _from_real(field_id: str, budget_k: int = 5) -> AdaptiveInvestigation:
    from microscientist_core.fields import (
        afm_path,
        brass_survey,
        polymer_fine_survey,
        wire_60_survey,
    )
    from microscientist_core.loader import load_channel
    from microscientist_core.quadrants import quadrant_maps

    if field_id == "brass_eval":
        sf = brass_survey("evaluation")
        side = 50
    elif field_id == "polymer_fine":
        sf = polymer_fine_survey()
        side = 50
    elif field_id == "wire_60um":
        sf = wire_60_survey()
        side = 200
    else:
        raise KeyError(field_id)
    afm = load_channel(afm_path(field_id), "held_out_afm")
    se = sf.se.astype(float)
    step = max(1, se.shape[0] // 256)
    se_s = se[::step, ::step]
    gmag = qsum = None
    if sf.quadrants is not None:
        q = quadrant_maps(sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"])
        gmag = q["gmag"][::step, ::step]
        qsum = q["qsum"].astype(float)[::step, ::step]
    pitch = float(sf.se_grid.pitch_x_um) * step
    side_s = max(8, side // step)
    physical_um = side * float(sf.se_grid.pitch_x_um)
    survey_grid = GridSpec(
        shape_yx=se_s.shape,
        origin_x_um=sf.se_grid.origin_x_um,
        origin_y_um=sf.se_grid.origin_y_um,
        width_um=sf.se_grid.width_um,
        height_um=sf.se_grid.height_um,
        x_increasing_with_col=sf.se_grid.x_increasing_with_col,
        y_increasing_with_row=sf.se_grid.y_increasing_with_row,
    )
    return AdaptiveInvestigation(
        field_id=field_id,
        se=se_s,
        afm=np.full(se_s.shape, np.nan),  # never zoom/resize AFM onto survey
        gmag=gmag,
        qsum=qsum,
        pitch_y_um=pitch,
        pitch_x_um=pitch,
        side=side_s,
        budget_k=budget_k,
        stride=max(4, side_s // 2),
        origin_y_um=survey_grid.origin_y_um,
        origin_x_um=survey_grid.origin_x_um,
        config=AdaptiveGPConfig(seed=0, lengthscale_um=pitch * side_s, redundancy_um=pitch * side_s * 0.8),
        label="EXPLORATORY_REAL_STAGE",
        survey_grid=survey_grid,
        afm_native=afm.array,
        afm_grid=afm.grid,
        physical_window_um=physical_um,
    )


def create_session(
    *,
    field_id: str = "synthetic_demo",
    budget_k: int = 5,
    seed: int = 101,
    owner: str = "anonymous",
) -> Dict[str, Any]:
    with _CREATE_LOCK:
        _purge_expired()
        if len(_SESSIONS) >= _max_sessions():
            oldest = min(_SESSIONS.items(), key=lambda kv: kv[1]["created"])[0]
            _SESSIONS.pop(oldest, None)
        sid = str(uuid4())
        try:
            if is_synthetic_field(field_id):
                # Ignore client seed for approved specimens — identity is field_id → demo seed.
                # Legacy callers may pass seed=101; still bind the approved specimen.
                try:
                    resolve_specimen(field_id)
                    syn_field = field_id
                except KeyError:
                    syn_field = "synthetic_demo"
                inv = _from_synthetic(field_id=syn_field, budget_k=budget_k)
            else:
                inv = _from_real(field_id, budget_k=budget_k)
        except (FileNotFoundError, KeyError) as exc:
            raise FileNotFoundError(
                f"Private dataset for {field_id!r} is not mounted. Use an approved synthetic specimen "
                f"(synthetic_demo / synth_*) on Render/public hosts. detail={exc}"
            ) from exc
        _SESSIONS[sid] = {
            "inv": inv,
            "created": time.time(),
            "owner": owner,
            "field_id": inv.field_id,
            "budget_k": budget_k,
            "seed": getattr(inv, "config", None).seed if getattr(inv, "config", None) else seed,
            "reference_reveal_allowed": False,  # server-owned; never from client body
        }
        start = inv.start_investigation()
        return {"session_id": sid, **start}


def get_session(session_id: str) -> AdaptiveInvestigation:
    _purge_expired()
    if session_id not in _SESSIONS:
        raise KeyError(f"Unknown adaptive session {session_id}")
    return _SESSIONS[session_id]["inv"]


def session_meta(session_id: str) -> Dict[str, Any]:
    _purge_expired()
    if session_id not in _SESSIONS:
        raise KeyError(f"Unknown adaptive session {session_id}")
    meta = _SESSIONS[session_id]
    return {
        "session_id": session_id,
        "owner": meta["owner"],
        "field_id": meta["field_id"],
        "budget_k": meta["budget_k"],
        "reference_reveal_allowed": meta["reference_reveal_allowed"],
        "age_s": time.time() - meta["created"],
    }


def dispatch(session_id: str, tool: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    with _DISPATCH_LOCK:
        return _dispatch(session_id, tool, dict(args or {}))


def _dispatch(session_id: str, tool: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    inv = get_session(session_id)
    meta = _SESSIONS[session_id]
    args = args or {}
    # Client cannot authorize its own reference reveal via args
    args.pop("reference_reveal_allowed", None)
    args.pop("allow_afm", None)
    args.pop("replay_state", None)

    if tool == "start_investigation":
        return {"status": "error", "reason": "Create a new session to restart an investigation"}
    if tool == "inspect_available_evidence":
        return {
            "status": "ok",
            "field_id": inv.field_id,
            "n_candidates": len(inv.planner.candidates),
            "n_observed": len(inv.planner.observed_ids),
            "n_unobservable": len(inv.planner.unobservable_ids),
            "budget_remaining": inv.budget_k - len(inv.steps),
            "label": inv.label,
            "mode": inv.mode,
            "not_live_microscope": True,
            "channels": "survey SE/BSD features only until reveal",
            "mapping": "stage_coordinate_native_afm" if inv.afm_grid is not None else "co_registered",
        }
    if tool == "propose_next_measurement":
        return inv.propose_next_measurement()
    if tool == "inspect_prediction":
        return inv.inspect_prediction()
    if tool == "inspect_uncertainty":
        return inv.inspect_uncertainty()
    if tool == "lock_measurement":
        out = inv.lock_measurement()
        if out.get("status") == "ok":
            meta["reference_reveal_allowed"] = True  # server grants after lock only
        return out
    if tool == "reveal_recorded_observation":
        if not meta.get("reference_reveal_allowed"):
            return {"status": "WITHHELD", "reason": "server-owned reveal permission required (lock first)"}
        out = inv.reveal_recorded_observation()
        meta["reference_reveal_allowed"] = False  # one-shot
        return out
    if tool == "update_scientific_model":
        return inv.update_scientific_model()
    if tool == "summarize_investigation":
        return inv.summarize_investigation()
    return {"status": "unknown_tool", "tool": tool}
