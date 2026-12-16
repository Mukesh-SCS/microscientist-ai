"""MicroScientist AI Studio API — experiment-registry–backed frozen engine."""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from microscientist_core.config import PROJECT_ROOT
from microscientist_core.protocol import load_protocol_freeze, verify_freeze_hash
from studio.api.claude_agent import (
    agent_status,
    answer_with_claude_or_fallback,
    cancel_request,
    claude_stream,
    load_project_dotenv,
)
from studio.api.experiments import (
    default_run,
    get_run,
    list_experiments,
    require_artifact,
)
from studio.api.naming import FIELD_DISPLAY, policy_catalog

# Explicit path — safe under scripts and stdin; never search the call stack blindly.
load_project_dotenv()

SPLITS = PROJECT_ROOT / "splits"

app = FastAPI(
    title="MicroScientist AI Studio",
    description="Evidence-grounded correlative microscopy research API.",
    version="0.4.0",
)
# Local / private research default. Do not expose the connected backend publicly
# until authentication, CORS allowlists, and data permissions are configured.
_CORS = [o.strip() for o in os.environ.get("STUDIO_CORS_ORIGINS", "http://127.0.0.1:5173,http://localhost:5173").split(",") if o.strip()]
if os.environ.get("STUDIO_ALLOW_OPEN_CORS", "").lower() in ("1", "true"):
    _CORS = ["*"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_CORS,
    # Credentials only meaningful with an explicit origin allowlist (never with *)
    allow_credentials=("*" not in _CORS),
    allow_methods=["*"],
    allow_headers=["*"],
)


def _resolve_run(run_id: Optional[str]):
    try:
        return get_run(run_id)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise HTTPException(404, f"Missing artifact: {path.name}")
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _json_load(path: Path) -> Any:
    if not path.is_file():
        raise HTTPException(404, f"Missing artifact: {path.name}")
    return json.loads(path.read_text())


def _artifact_csv(run_id: Optional[str], name: str) -> list[dict[str, str]]:
    run = _resolve_run(run_id)
    try:
        path = require_artifact(run, name)
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    return _read_csv(path)


@app.get("/api/health")
def health() -> dict[str, Any]:
    from studio.api.access_control import access_status
    from studio.api.deployment_profile import dataset_availability

    freeze_ok = verify_freeze_hash()
    try:
        run = default_run()
        default_id = run.run_id
        default_status = run.scientific_status
    except FileNotFoundError:
        default_id = None
        default_status = "UNAVAILABLE"
    ai = agent_status()
    access = access_status()
    data_dir = PROJECT_ROOT / "data"
    deploy = dataset_availability()
    commit = (
        os.environ.get("RENDER_GIT_COMMIT")
        or os.environ.get("GITHUB_SHA")
        or os.environ.get("MICROSCIENTIST_GIT_COMMIT")
        or "unknown"
    )
    return {
        "status": "ok" if freeze_ok else "degraded",
        "protocol_freeze_verified": freeze_ok,
        "mode": "offline_replay",
        "registration": "SYNTHETIC_KNOWN" if deploy.get("default_field_id", "").startswith(("synth", "synthetic")) else "LIMITED",
        "validated_primary": "NA",
        "default_run_id": default_id,
        "default_run_status": default_status,
        "default_field_id": deploy["default_field_id"],
        "default_policy_id": deploy["default_policy_id"],
        "deployment_profile": deploy["profile"],
        "version": "0.7.0",
        "deployment_commit": commit[:40],
        "serve_static": os.environ.get("MICROSCIENTIST_SERVE_STATIC") == "1",
        "private_datasets_mounted": bool(deploy["any_real_imagery"]),
        "synthetic_demo_available": True,
        "dataset_availability": {
            "profile": deploy["profile"],
            "any_real_imagery": deploy["any_real_imagery"],
            "real_fields": deploy["real_fields"],
            "synthetic_available": True,
            "sponsor_data_in_public_release": False,
        },
        "ai": {
            "claude_configured": ai["claude_configured"],
            "claude_ready": _ready(ai, access),
            "provider": ai["provider"],
            "default_model": ai["default_model"] if ai["claude_configured"] else None,
            "approved_models": ai["approved_models"],
            "api_key_exposed_to_frontend": False,
            **access,
        },
    }


@app.get("/api/experiments")
def experiments() -> list[dict[str, Any]]:
    return list_experiments()


@app.get("/api/experiments/{run_id}")
def experiment_detail(run_id: str) -> dict[str, Any]:
    run = _resolve_run(run_id)
    return run.to_dict()


@app.get("/api/protocol")
def protocol(run_id: Optional[str] = None) -> dict[str, Any]:
    run = _resolve_run(run_id)
    proto = load_protocol_freeze()
    params = _json_load(SPLITS / "parameter_freeze_v1.json")
    hash_path = run.prospective_dir / "target_hashes.json"
    hashes = _json_load(hash_path) if hash_path.is_file() else {}
    return {
        "run_id": run.run_id,
        "scientific_status": run.scientific_status,
        "protocol_freeze_sha256": proto.get("freeze_sha256"),
        "parameter_freeze_sha256": params.get("parameter_freeze_sha256"),
        "prospective_target_hashes": hashes,
        "budget_K": 5,
        "placement": "LIMITED_conditional_nominal_stage_replay",
        "validated_primary": "NA",
        "eds_proxy": "NA",
        "directional_geometry": "BLOCKED",
        "m1_equals_b5": True,
        "m1_b5_note": "Shared Gmag score map by design; not independent improvements",
        "m2_label": "equal-weight fusion of available scaled survey maps",
        "known_limitations": run.known_limitations,
    }


@app.get("/api/scientific/audit")
def scientific_audit(run_id: Optional[str] = None) -> dict[str, Any]:
    run = _resolve_run(run_id)
    try:
        baseline = _read_csv(require_artifact(run, "baseline_comparison.csv"))
        targets = _read_csv(require_artifact(run, "targets.csv", kind="prospective"))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc

    def wins(field: str, policy: str):
        return [
            (r["rank"], r["r0"], r["c0"], r["r1"], r["c1"])
            for r in targets
            if r["field"] == field and r["policy"] == policy
        ]

    m1_b5 = {
        f: wins(f, "M1_quadrant_evidence") == wins(f, "B5_bsd_diffmag")
        for f in ("brass_eval", "polymer_fine", "wire_60um")
    }
    brass = {r["policy"]: r.get("coverage") for r in baseline if r["field"] == "brass_eval"}
    return {
        "run_id": run.run_id,
        "scientific_status": run.scientific_status,
        "m1_identical_to_b5_windows": m1_b5,
        "m1_b5_explanation": (
            "M1_quadrant_evidence uses the same array as B5_bsd_diffmag (orientation-invariant Gmag). "
            "Declared before evaluation; not double-counted as independent gains."
        ),
        "brass_coverages_nominal": brass,
        "m2_underperformance_explanation": (
            "M2 equal-weight fusion dilutes stronger single-channel signals; "
            "not calibrated uncertainty / not Bayesian IG. Negative result preserved."
        ),
        "selection_vs_modality": (
            "Window ranking uses policy score maps only. AFM/EDS labels are post-selection "
            "survey heuristics — not inputs to ranking and not validated accuracy."
        ),
        "registration": "LIMITED",
        "validated_primary": "NA",
        "retuning_forbidden": True,
        "known_limitations": run.known_limitations,
    }


@app.get("/api/fields")
def fields() -> list[dict[str, Any]]:
    """Workspace synthetics first; real FusionScope fields under research_results when present."""
    from studio.api.deployment_profile import real_field_records
    from studio.api.synthetic_demo import synthetic_field_catalog

    # Six approved synthetic specimens for the connected public workspace
    out = synthetic_field_catalog()
    # Real fields: available only when packages are mounted; never substitute synthetic imagery
    out.extend(real_field_records())
    return out


@app.get("/api/policies")
def policies() -> list[dict[str, Any]]:
    return policy_catalog()


@app.get("/api/results/baseline")
def baseline(field: Optional[str] = None, run_id: Optional[str] = None) -> list[dict[str, Any]]:
    rows = _artifact_csv(run_id, "baseline_comparison.csv")
    if field:
        rows = [r for r in rows if r.get("field") == field]
    return rows


@app.get("/api/results/random")
def random_results(run_id: Optional[str] = None) -> list[dict[str, Any]]:
    return _artifact_csv(run_id, "random_policy_results.csv")


@app.get("/api/results/vs-random")
def vs_random(run_id: Optional[str] = None) -> list[dict[str, Any]]:
    return _artifact_csv(run_id, "proposed_vs_random.csv")


@app.get("/api/results/geometry")
def geometry(run_id: Optional[str] = None) -> list[dict[str, Any]]:
    return _artifact_csv(run_id, "geometry_comparison.csv")


@app.get("/api/results/failures")
def failures(run_id: Optional[str] = None) -> list[dict[str, Any]]:
    return _artifact_csv(run_id, "failure_cases.csv")


@app.get("/api/results/budget")
def budget(field: Optional[str] = None, run_id: Optional[str] = None) -> list[dict[str, Any]]:
    rows = _artifact_csv(run_id, "budget_sensitivity.csv")
    if field:
        rows = [r for r in rows if r.get("field") == field]
    return rows


@app.get("/api/results/registration-sensitivity")
def registration_sensitivity(
    field: Optional[str] = None, run_id: Optional[str] = None
) -> list[dict[str, Any]]:
    rows = _artifact_csv(run_id, "registration_sensitivity.csv")
    if field:
        rows = [r for r in rows if r.get("field") == field]
    return rows


@app.get("/api/results/ablation")
def ablation(field: Optional[str] = None, run_id: Optional[str] = None) -> list[dict[str, Any]]:
    rows = _artifact_csv(run_id, "ablation_results.csv")
    if field:
        rows = [r for r in rows if r.get("field") == field]
    return rows


_AFM_SCORING_COLS = frozenset(
    {
        "n_native_afm_samples",
        "frac_physical_afm_support",
        "n_high_relief_proxy_samples",
        "coverage_contribution",
        "policy_coverage_reference_only",
        "observability",
    }
)


@app.get("/api/results/window-metrics")
def window_metrics(
    request: Request,
    field: Optional[str] = None,
    policy: Optional[str] = None,
    run_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> Any:
    rows = _artifact_csv(run_id, "window_metrics.csv")
    if field:
        rows = [r for r in rows if r.get("field") == field]
    if policy:
        rows = [r for r in rows if r.get("policy") == policy]
    # Post-selection AFM scoring columns require server-owned reveal
    allowed = False
    if session_id:
        from studio.api.studio_sessions import get_studio_session

        try:
            sess = get_studio_session(session_id, owner=_owner(request))
            allowed = bool(
                sess.reference_reveal_allowed
                and sess.target_lock_verified
                and sess.replay_state == "revealed"
                and not sess.planning_mode
                and sess.field_id == field
                and sess.policy_id == policy
                and sess.run_id == _resolve_run(run_id).run_id
            )
        except (KeyError, PermissionError):
            allowed = False
    if not allowed:
        scrubbed = []
        for r in rows:
            scrubbed.append({k: v for k, v in r.items() if k not in _AFM_SCORING_COLS})
        return {
            "status": "survey_geometry_only",
            "scoring_withheld": True,
            "reason": "AFM scoring columns require server-owned lock+reveal session",
            "rows": scrubbed,
        }
    return {"status": "ok", "scoring_withheld": False, "rows": [r for r in rows if (r.get("region_id") or f"{r.get('field')}:{r.get('policy')}:r{r.get('rank')}") == sess.region_id]}


@app.get("/api/results/summary")
def results_summary(run_id: Optional[str] = None) -> dict[str, Any]:
    run = _resolve_run(run_id)
    baseline_rows = _artifact_csv(run.run_id, "baseline_comparison.csv")
    try:
        random_rows = _artifact_csv(run.run_id, "random_policy_results.csv")
    except HTTPException:
        random_rows = []
    return {
        "run_id": run.run_id,
        "scientific_status": run.scientific_status,
        "materials": 3,
        "measurement_budget_K": 5,
        "registration": "LIMITED",
        "validated_primary_metric": "NA",
        "eds_proxy": "NA",
        "directional_geometry": "BLOCKED",
        "baseline_rows": len(baseline_rows),
        "random_fields": random_rows,
        "source": str(run.evaluation_dir.relative_to(PROJECT_ROOT)),
        "known_limitations": run.known_limitations,
        "no_fabricated_confidence": True,
    }


@app.get("/api/planner/targets")
def planner_targets(
    field: str = Query(...),
    policy: str = Query("M2_reliability_fusion"),
    run_id: Optional[str] = None,
) -> dict[str, Any]:
    """Exact field/policy for the requested run — no silent policy or run fallback."""
    from studio.api.synthetic_demo import is_synthetic_field, synthetic_targets

    run = _resolve_run(run_id)
    if is_synthetic_field(field):
        from studio.api.synthetic_demo import select_synthetic_windows

        selected = select_synthetic_windows(field, policy, k=5)
        rows = selected["windows"]
        return {
            "run_id": "synthetic_demo",
            "field": field,
            "policy": selected.get("policy", policy),
            "status": selected.get("status", "unavailable"),
            "targets": rows,
            "synthetic": True,
            "m1_equivalent_to_b5": policy in ("M1_quadrant_evidence", "B5_bsd_diffmag"),
            "K": int(selected.get("requested_K", 5)),
            "requested_measurements": int(selected.get("requested_K", 5)),
            "available_targets": selected.get("eligible_targets"),
            "available_targets_note": selected.get("eligible_targets_note"),
            "selected_targets": int(selected.get("selected_targets", len(rows))),
            "completed_observations": int(selected.get("completed_observations", 0)),
            "seed": selected.get("seed"),
            "scenario": selected.get("scenario"),
            "reason": selected.get("reason"),
            "coordinate_convention": selected.get("coordinate_convention", "pixel_center"),
            "note": "Interactive scientific selection on synthetic_world_v2 — not a frozen factorial artifact",
        }
    try:
        rows = _read_csv(require_artifact(run, "targets.csv", kind="prospective"))
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    out = [r for r in rows if r.get("field") == field and r.get("policy") == policy]
    if not out:
        return {
            "run_id": run.run_id,
            "field": field,
            "policy": policy,
            "status": "unavailable",
            "targets": [],
            "reason": (
                "No locked targets for this field/policy "
                "(e.g. BSD methods on wire, or unknown policy)."
            ),
            "m1_equivalent_to_b5": policy in ("M1_quadrant_evidence", "B5_bsd_diffmag"),
        }
    return {
        "run_id": run.run_id,
        "field": field,
        "policy": policy,
        "status": "ok",
        "targets": out,
        "m1_equivalent_to_b5": policy in ("M1_quadrant_evidence", "B5_bsd_diffmag"),
        "note": (
            "M1 and B5 share the same Gmag map by design"
            if policy in ("M1_quadrant_evidence", "B5_bsd_diffmag")
            else None
        ),
    }


@app.get("/api/planner/recommendations")
def recommendations(
    field: Optional[str] = None,
    policy: Optional[str] = None,
    run_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=500),
) -> list[dict[str, Any]]:
    from studio.api.synthetic_demo import is_synthetic_field, synthetic_recommendations

    run = _resolve_run(run_id)
    if field and is_synthetic_field(field):
        recs = synthetic_recommendations(field)
    else:
        try:
            recs = _json_load(require_artifact(run, "recommendations.json", kind="prospective"))
        except FileNotFoundError as exc:
            raise HTTPException(404, str(exc)) from exc
    if field:
        recs = [r for r in recs if r.get("field") == field]
    if policy:
        recs = [r for r in recs if r.get("policy") == policy]
    return recs[:limit]


@app.get("/api/planner/export")
def planner_export(
    field: str, policy: str, fmt: str = "json", run_id: Optional[str] = None
) -> Response:
    payload_t = planner_targets(field=field, policy=policy, run_id=run_id)
    rows = payload_t.get("targets") or []
    recs = recommendations(field=field, policy=policy, run_id=run_id, limit=500)
    payload = {**payload_t, "recommendations": recs}
    if fmt == "csv":
        buf = io.StringIO()
        if rows:
            w = csv.DictWriter(buf, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        return Response(buf.getvalue(), media_type="text/csv")
    return Response(json.dumps(payload, indent=2), media_type="application/json")


@app.get("/api/discovery/maps")
def discovery_maps(field: str = Query(...), run_id: Optional[str] = None) -> dict[str, Any]:
    """Survey score-map availability for the Discovery page (not a new evaluation)."""
    run = _resolve_run(run_id)
    from studio.api.synthetic_demo import generate_maps, is_synthetic_field

    if is_synthetic_field(field):
        maps = generate_maps(field)
        has_bsd = bool(maps.get("has_bsd"))
        return {
            "run_id": "synthetic_demo",
            "field": field,
            "maps": [
                {"id": "se", "label": "SE contrast", "available": True},
                {"id": "gmag", "label": "BSD Gmag", "available": has_bsd},
                {"id": "qsum", "label": "BSD sum", "available": has_bsd},
                {"id": "texture", "label": "Texture", "available": True},
            ],
            "locked_targets_only": True,
            "note": "Synthetic maps for workflow demo (synthetic_world_v2)",
            "seed": maps.get("seed"),
            "scenario": maps.get("scenario"),
        }
    from studio.api.deployment_profile import dataset_availability

    real = dataset_availability()["real_fields"].get(field, {})
    if not real.get("available"):
        raise HTTPException(
            404,
            "Real specimen imagery is not mounted on this deployment. Select a synthetic specimen.",
        )
    has_bsd = field in ("brass_eval", "polymer_fine")
    return {
        "run_id": run.run_id,
        "field": field,
        "maps": [
            {"id": "se", "label": "SE survey", "available": True},
            {"id": "gmag", "label": "BSD detector-difference magnitude", "available": has_bsd},
            {"id": "qsum", "label": "BSD sum", "available": has_bsd},
            {
                "id": "texture",
                "label": "SE texture (preview via SE channel; locked scores in targets)",
                "available": True,
            },
        ],
        "locked_targets_only": True,
        "note": "Discovery inspects survey evidence and locked ROIs — does not mint new frozen targets",
        "missing": [] if has_bsd else ["BSD quadrants unavailable on wire"],
    }


@app.get("/api/replay/steps")
def replay_steps(
    request: Request,
    field: str = "brass_eval",
    policy: str = "M2_reliability_fusion",
    run_id: Optional[str] = None,
    session_id: Optional[str] = None,
) -> dict[str, Any]:
    run = _resolve_run(run_id)
    tpack = planner_targets(field=field, policy=policy, run_id=run.run_id)
    targets = tpack.get("targets") or []
    recs = recommendations(field=field, policy=policy, run_id=run.run_id, limit=10)
    retrospective = False
    if session_id:
        from studio.api.studio_sessions import get_studio_session
        try:
            sess = get_studio_session(session_id, owner=_owner(request))
            retrospective = bool(sess.reference_reveal_allowed and sess.target_lock_verified and not sess.planning_mode and sess.replay_state == "revealed" and (sess.field_id, sess.policy_id, sess.run_id) == (field, policy, run.run_id))
        except (KeyError, PermissionError):
            pass
    try:
        base = [
            r
            for r in _artifact_csv(run.run_id, "baseline_comparison.csv")
            if retrospective and r["field"] == field and r["policy"] == policy
        ]
    except HTTPException:
        base = []
    return {
        "mode": "offline_acquisition_replay",
        "not_live_microscope": True,
        "sequential_adaptation": False,
        "run_id": run.run_id,
        "field": field,
        "policy": policy,
        "steps": [
            {
                "id": "survey",
                "title": "Survey",
                "detail": "Load allowed SE (± BSD) survey channels only. Reference AFM/EDS hidden.",
                "reveal_reference": False,
            },
            {
                "id": "discover",
                "title": "Candidate discovery",
                "detail": f"Score map for {policy}; eligible centers with window containment.",
                "reveal_reference": False,
            },
            {
                "id": "lock",
                "title": "Target locking",
                "detail": "Verify hashed prospective targets before AFM/EDS scoring.",
                "targets": targets[:5],
                "lock_status": tpack.get("status"),
                "reveal_reference": False,
            },
            {
                "id": "recommend",
                "title": "Measurement recommendation",
                "detail": "Post-selection modality hypotheses from survey evidence.",
                "recommendations": recs[:5],
                "reveal_reference": False,
            },
            {
                "id": "reveal",
                "title": "Reference reveal",
                "detail": "Open held-out AFM for scoring only (placement LIMITED).",
                "reveal_reference": True,
            },
            {
                "id": "evaluate",
                "title": "Evaluation",
                "detail": "Top-decile AFM-gradient coverage on native grid.",
                "result": base[0] if base else {"status": "NA"},
                "reveal_reference": True,
            },
        ],
    }


@app.get("/api/figures/{name}")
def figure(name: str, run_id: Optional[str] = None) -> Response:
    """Serve figures bound to the selected experiment only — no cross-version fallback."""
    run = _resolve_run(run_id)
    safe = re.sub(r"[^a-zA-Z0-9_\-]", "", name)
    path = run.figure_dir / f"{safe}.png"
    if path.is_file():
        return Response(
            path.read_bytes(),
            media_type="image/png",
            headers={"X-Experiment-Run-Id": run.run_id},
        )
    raise HTTPException(
        404,
        f"Figure {safe!r} unavailable for experiment {run.run_id} "
        f"(no cross-version fallback).",
    )


@lru_cache(maxsize=64)
def _preview_cache_key(field_id: str, channel: str, max_side: int, brightness: float, contrast: float) -> str:
    return f"{field_id}:{channel}:{max_side}:{brightness}:{contrast}"


_PREVIEW_BYTES: dict[str, bytes] = {}


@app.get("/api/preview/{field_id}/{channel}")
def preview_channel(
    request: Request,
    field_id: str,
    channel: str,
    max_side: int = 768,
    brightness: float = 0.0,
    contrast: float = 1.0,
    session_id: Optional[str] = None,
    replay_state: str = "survey",
) -> Response:
    max_side = int(min(2048, max(64, max_side)))
    brightness = float(np.clip(brightness, -0.5, 0.5))
    contrast = float(np.clip(contrast, 0.25, 3.0))
    from studio.api.synthetic_demo import is_synthetic_field, synthetic_preview_array

    # Scoring-only AFM: require server-owned reveal permission (not client replay_state alone)
    # Synthetic AFM is demonstration data (not confidential) but still gated for workflow fidelity.
    if channel == "afm" and not is_synthetic_field(field_id):
        from studio.api.studio_sessions import get_studio_session

        allowed = False
        if session_id:
            try:
                sess = get_studio_session(session_id, owner=_owner(request))
                allowed = bool(
                    sess.reference_reveal_allowed
                    and sess.target_lock_verified
                    and sess.replay_state == "revealed"
                    and not sess.planning_mode
                    and sess.field_id == field_id
                )
            except (KeyError, PermissionError):
                allowed = False
        if not allowed:
            raise HTTPException(
                403,
                "AFM preview WITHHELD: requires server-owned lock+reveal session "
                f"(HTTP body cannot self-authorize; client_replay_state={replay_state!r})",
            )
    # Bound preview cache by entry count (memory)
    if len(_PREVIEW_BYTES) > 48:
        # Drop arbitrary half of entries
        for k in list(_PREVIEW_BYTES.keys())[:24]:
            _PREVIEW_BYTES.pop(k, None)
    cache_k = _preview_cache_key(field_id, channel, max_side, brightness, contrast)
    if cache_k in _PREVIEW_BYTES:
        from studio.api.synthetic_demo import is_synthetic_field as _is_syn

        reg_hdr = "SYNTHETIC_KNOWN" if _is_syn(field_id) else "LIMITED"
        return Response(
            _PREVIEW_BYTES[cache_k],
            media_type="image/png",
            headers={"X-Registration": reg_hdr, "X-Cache": "HIT"},
        )

    if is_synthetic_field(field_id):
        try:
            arr, meta = synthetic_preview_array(channel, field_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
    else:
        from studio.api.deployment_profile import dataset_availability

        real = dataset_availability()["real_fields"].get(field_id)
        if not real or not real.get("available"):
            raise HTTPException(
                404,
                "Real specimen imagery is not mounted. Synthetic imagery is never substituted "
                "for sponsor data. Select an approved synthetic specimen.",
            )
        try:
            from microscientist_core.fields import (
                brass_survey,
                polymer_fine_survey,
                wire_60_survey,
                afm_path,
            )
            from microscientist_core.loader import load_channel
            from microscientist_core.quadrants import quadrant_maps
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(503, f"Engine unavailable: {exc}") from exc

        try:
            if field_id == "brass_eval":
                sf = brass_survey("evaluation")
            elif field_id == "polymer_fine":
                sf = polymer_fine_survey()
            elif field_id == "wire_60um":
                sf = wire_60_survey()
            else:
                raise HTTPException(404, "Unknown field")
        except FileNotFoundError as exc:
            raise HTTPException(404, "Dataset not mounted locally") from exc

        arr = None
        meta = {
            "channel": channel,
            "registration": "LIMITED",
            "pitch_y_um": sf.se_grid.pitch_y_um,
            "pitch_x_um": sf.se_grid.pitch_x_um,
            "native_row_offset": sf.native_row_offset,
            "displayed_shape_yx": list(sf.se.shape),
            "native_shape_yx": list(sf.native_shape_yx or sf.se.shape),
            "split_cropped_before_features": sf.split_cropped_before_features,
            "not_certified_alignment": True,
        }

        if channel == "se":
            arr = sf.se.astype(float)
        elif channel in ("gmag", "bsd") and sf.quadrants is not None:
            q = quadrant_maps(
                sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"]
            )
            arr = q["gmag"]
        elif channel == "qsum" and sf.quadrants is not None:
            q = quadrant_maps(
                sf.quadrants["ne"], sf.quadrants["nw"], sf.quadrants["se"], sf.quadrants["sw"]
            )
            arr = q["qsum"].astype(float)
        elif channel == "afm":
            afm = load_channel(afm_path(field_id), "held_out_afm")
            arr = afm.array.astype(float)
            meta["pitch_y_um"] = afm.grid.pitch_y_um
            meta["pitch_x_um"] = afm.grid.pitch_x_um
            meta["note"] = "Scoring channel after target lock"
        elif channel == "eds":
            # Uncalibrated intensity maps when present — never quantitative proxy
            eds_candidates = {
                "brass_eval": [
                    PROJECT_ROOT
                    / "data"
                    / "FusionScope_Hackathon_Brass_Dataset_20261202"
                    / "FusionScope_Hackathon_Brass_Dataset_20261202"
                    / "data"
                    / "Brass"
                    / "SEM_BSD_AFM"
                ],
            }
            raise HTTPException(
                404,
                "EDS intensity preview: quantitative proxy NA; map serving restricted — use local package tools",
            )
        else:
            raise HTTPException(404, f"Channel {channel} unavailable for {field_id}")

    if arr is None or not np.isfinite(arr).any():
        raise HTTPException(404, "Empty array")

    h, w = arr.shape[:2]
    scale = max(h, w) / float(max_side)
    if scale > 1:
        ys = np.linspace(0, h - 1, int(h / scale)).astype(int)
        xs = np.linspace(0, w - 1, int(w / scale)).astype(int)
        arr = arr[np.ix_(ys, xs)]

    finite = arr[np.isfinite(arr)]
    lo, hi = np.percentile(finite, [2, 98])
    if hi <= lo:
        hi = lo + 1e-6
    norm = np.clip((arr - lo) / (hi - lo), 0, 1)
    norm = np.clip((norm - 0.5) * contrast + 0.5 + brightness, 0, 1)
    norm = np.nan_to_num(norm, nan=0.0)
    img_u8 = (norm * 255).astype(np.uint8)

    from PIL import Image, ImageDraw

    im = Image.fromarray(img_u8, mode="L").convert("RGB")
    # Scale bar derives from the displayed x pitch and fits small previews.
    pitch = float(meta.get("pitch_x_um") or 0)
    if pitch > 0 and im.width >= 64 and im.height >= 32:
        display_pitch = pitch * (w - 1) / max(1, im.width - 1)
        limit_um = display_pitch * im.width * 0.25
        choices = [m * 10.0**e for e in range(-4, 5) for m in (1, 2, 5)]
        fitting = [v for v in choices if v <= limit_um and v / display_pitch >= 5]
        if fitting:
            bar_um = max(fitting)
            bar_px = int(round(bar_um / display_pitch))
            draw = ImageDraw.Draw(im)
            x0, y0 = 12, im.height - 18
            draw.rectangle([x0, y0, x0 + bar_px, y0 + 3], fill=(45, 212, 191))
            draw.text((x0, y0 - 12), f"{bar_um:g} µm", fill=(232, 238, 244))

    buf = io.BytesIO()
    im.save(buf, format="PNG")
    payload = buf.getvalue()
    _PREVIEW_BYTES[cache_k] = payload
    headers = {
        "X-Registration": str(meta.get("registration", "LIMITED")),
        "X-Pitch-X-Um": str(meta.get("pitch_x_um")),
        "X-Pitch-Y-Um": str(meta.get("pitch_y_um")),
        "X-Array-Shape": f"{h}x{w}",
        "X-Displayed-Shape": f"{im.height}x{im.width}",
        "X-Not-Certified-Alignment": "1",
        "X-Cache": "MISS",
    }
    return Response(payload, media_type="image/png", headers=headers)


@app.get("/api/preview/{field_id}/{channel}/meta")
def preview_meta(field_id: str, channel: str = "se") -> dict[str, Any]:
    """Native/display geometry metadata without transferring pixels."""
    from studio.api.synthetic_demo import is_synthetic_field, synthetic_preview_array

    if channel == "afm" and not is_synthetic_field(field_id):
        raise HTTPException(403, "AFM reference geometry unavailable through survey metadata")
    if is_synthetic_field(field_id):
        _, meta = synthetic_preview_array(channel if channel != "eds" else "eds", field_id)
        return meta
    from studio.api.deployment_profile import dataset_availability

    real = dataset_availability()["real_fields"].get(field_id)
    if not real or not real.get("available"):
        raise HTTPException(404, "Dataset not mounted")
    try:
        from microscientist_core.fields import brass_survey, polymer_fine_survey, wire_60_survey

        if field_id == "brass_eval":
            sf = brass_survey("evaluation")
        elif field_id == "polymer_fine":
            sf = polymer_fine_survey()
        elif field_id == "wire_60um":
            sf = wire_60_survey()
        else:
            raise HTTPException(404, "Unknown field")
    except FileNotFoundError as exc:
        raise HTTPException(404, "Dataset not mounted") from exc
    return {
        "field": field_id,
        "channel": channel,
        "displayed_shape_yx": list(sf.se.shape),
        "native_shape_yx": list(sf.native_shape_yx or sf.se.shape),
        "native_row_offset": sf.native_row_offset,
        "native_col_offset": sf.native_col_offset,
        "pitch_x_um": sf.se_grid.pitch_x_um,
        "pitch_y_um": sf.se_grid.pitch_y_um,
        "width_um": sf.se_grid.width_um,
        "height_um": sf.se_grid.height_um,
        "origin_x_um": sf.se_grid.origin_x_um,
        "origin_y_um": sf.se_grid.origin_y_um,
        "x_increasing_with_col": sf.se_grid.x_increasing_with_col,
        "y_increasing_with_row": sf.se_grid.y_increasing_with_row,
        "registration": "LIMITED",
        "not_certified_alignment": True,
    }


class AdaptiveStart(BaseModel):
    field_id: str = "synthetic_demo"
    budget_k: int = Field(5, ge=1, le=10)
    seed: int = 101


class AdaptiveToolCall(BaseModel):
    session_id: str
    tool: str
    args: Optional[dict[str, Any]] = None


@app.post("/api/adaptive/start")
def adaptive_start(body: AdaptiveStart) -> dict[str, Any]:
    from studio.api.adaptive_session import create_session

    try:
        return create_session(field_id=body.field_id, budget_k=body.budget_k, seed=body.seed)
    except FileNotFoundError as exc:
        raise HTTPException(503, str(exc)) from exc
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, str(exc)) from exc


@app.post("/api/adaptive/tool")
def adaptive_tool(body: AdaptiveToolCall) -> dict[str, Any]:
    from studio.api.adaptive_session import dispatch

    try:
        return dispatch(body.session_id, body.tool, body.args)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


@app.get("/api/adaptive/{session_id}/summary")
def adaptive_summary(session_id: str) -> dict[str, Any]:
    from studio.api.adaptive_session import dispatch

    try:
        return dispatch(session_id, "summarize_investigation")
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc


class AgentAsk(BaseModel):
    question: str = Field(..., min_length=1, max_length=4000)
    field: Optional[str] = None
    policy: Optional[str] = None
    region_id: Optional[str] = None
    run_id: Optional[str] = None
    evaluation_run_id: Optional[str] = None
    session_id: Optional[str] = None
    model: Optional[str] = None
    review: bool = False
    light: bool = False
    force_offline: bool = False
    # Client UI intent only — server session state authorizes reveal
    replay_state: str = "survey"
    target_lock_verified: bool = False
    planning_mode: bool = True
    request_id: Optional[str] = None
    stream: bool = False


class AgentCancel(BaseModel):
    request_id: str = Field(..., min_length=1, max_length=128)
    session_id: Optional[str] = Field(default=None, max_length=128)


def _owner(request: Request) -> str:
    from studio.api.access_control import identity_key, require_secure_credentials

    auth = request.headers.get("authorization")
    if auth:
        require_secure_credentials(request)
    owner = identity_key(request, auth)
    if auth and not owner.startswith("tok:"):
        from studio.api.access_control import note_unlock_failure
        note_unlock_failure(request)
    return owner


def _owned_session(request: Request, sid: str, *, touch: bool = True):
    from studio.api.studio_sessions import get_studio_session

    try:
        return get_studio_session(sid, owner=_owner(request), touch=touch)
    except KeyError as exc:
        raise HTTPException(410, "Session expired. Start a new investigation.") from exc
    except PermissionError as exc:
        raise HTTPException(403, "Session ownership mismatch.") from exc


def _ready(ai, access):
    return bool(ai["claude_configured"] and access["public_claude_enabled"]
                and access["judge_token_configured"] and access["postgres_ready_for_claude"])


@app.get("/api/agent/status")
def agent_ai_status(request: Request, response: Response) -> dict[str, Any]:
    """Public AI capability status — never includes API keys."""
    from studio.api.access_control import access_status
    from studio.api.studio_sessions import spending_status
    from studio.api import spend_ledger

    response.headers["Cache-Control"] = "private, no-store"
    sid = request.headers.get("x-studio-session")
    owner = _owned_session(request, sid, touch=False).owner if sid else _owner(request)
    st = agent_status()
    access = access_status()
    st["sessions"] = spending_status()
    st["access"] = access
    st["spend"] = spend_ledger.spending_status()
    # Flatten auth flags for the Studio UI state machine
    st.update(access)
    # Do not present a default model as "active" unless Claude is actually configured
    if not st.get("claude_configured"):
        st["default_model"] = None
        st["primary_model"] = None
    st["public_pages_uses_api_key"] = False
    st["public_claude_default"] = False
    st["ledger_ready"] = bool(st["spend"].get("ledger_available"))
    st["postgres_ready_for_claude"] = bool(access["postgres_ready_for_claude"] and st["spend"].get("postgres_ready_for_claude"))
    st["judge_authenticated"] = owner.startswith("tok:")
    st["claude_ready"] = _ready(st, st)
    spend = st["spend"]
    st["budget_exhausted"] = False
    if st["claude_ready"]:
        try:
            exhausted = spend["global_spend_usd"] >= spend["global_cap_usd"]
            if st["judge_authenticated"]:
                exhausted |= spend_ledger.identity_spent(owner) >= spend["identity_cap_usd"]
                if sid:
                    exhausted |= spend_ledger.session_spent(sid) >= spend["session_cap_usd"]
            st["budget_exhausted"] = exhausted
            st["claude_ready"] = not exhausted
        except Exception:
            st["postgres_ready_for_claude"] = st["claude_ready"] = False
    # Never expose obsolete filesystem ledger paths
    st.pop("ledger_path", None)
    if isinstance(st.get("sessions"), dict):
        st["sessions"].pop("ledger_path", None)
    if isinstance(st.get("spend"), dict):
        st["spend"].pop("ledger_path", None)
    return st


@app.post("/api/agent/session")
def agent_session_create(request: Request) -> dict[str, Any]:
    from studio.api.studio_sessions import create_studio_session

    owner = _owner(request)
    if request.headers.get("authorization") and not owner.startswith("tok:"):
        raise HTTPException(401, "Authentication expired.")
    sess = create_studio_session(owner=owner)
    return {"session_id": sess.session_id, "server_owned": True, "replay_state": sess.replay_state}


class VerifyLockBody(BaseModel):
    session_id: str
    field: str
    policy: str
    region_id: str
    run_id: Optional[str] = None


@app.post("/api/agent/verify-lock")
def agent_verify_lock(body: VerifyLockBody, request: Request) -> dict[str, Any]:
    """Server-side target lock verification — never trust client reveal flags alone."""
    from studio.api.studio_sessions import grant_reference_reveal

    sess = _owned_session(request, body.session_id)
    run = _resolve_run(body.run_id)
    try:
        path = require_artifact(run, "targets.csv", kind="prospective")
    except FileNotFoundError as exc:
        raise HTTPException(404, str(exc)) from exc
    # The lock is only valid for the immutable target file, not a client flag.
    hash_path = path.parent / "target_hashes.json"
    try:
        expected = json.loads(hash_path.read_text())["targets.csv"]
    except (OSError, KeyError, ValueError) as exc:
        raise HTTPException(409, "Target hash unavailable") from exc
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise HTTPException(409, "Target hash mismatch")
    rows = _read_csv(path)
    ok = False
    for row in rows:
        rid = row.get("region_id") or f"{row.get('field')}:{row.get('policy')}:r{row.get('rank')}"
        if rid == body.region_id and row.get("field") == body.field and row.get("policy") == body.policy:
            ok = True
            break
    if not ok:
        sess.target_lock_verified = False
        sess.reference_reveal_allowed = False
        sess.replay_state = "survey"
        return {"verified": False, "reason": "region not in locked targets for field/policy", "session_id": sess.session_id}
    sess.field_id = body.field
    sess.policy_id = body.policy
    sess.region_id = body.region_id
    sess.run_id = run.run_id
    sess.planning_mode = True
    grant_reference_reveal(sess)
    return {
        "verified": True,
        "session_id": sess.session_id,
        "replay_state": sess.replay_state,
        "reference_reveal_allowed": sess.reference_reveal_allowed,
        "server_owned": True,
    }


@app.post("/api/agent/reveal")
def agent_reveal(body: VerifyLockBody, request: Request) -> dict[str, Any]:
    """Explicit transition to retrospective review of a verified static target.

    This is not the adaptive local-observation API. Whole-field AFM preview is
    retrospective and must never be treated as an online measurement.
    """
    sess = _owned_session(request, body.session_id)
    if not (sess.target_lock_verified and sess.reference_reveal_allowed and
            (sess.field_id, sess.policy_id, sess.run_id, sess.region_id) ==
            (body.field, body.policy, _resolve_run(body.run_id).run_id, body.region_id)):
        raise HTTPException(403, "Verified target context required")
    sess.planning_mode = False
    sess.replay_state = "revealed"
    return {"status": "ok", "replay_state": "revealed", "retrospective_only": True}


def _bind_agent_session(body: AgentAsk, *, owner: str = "anonymous"):
    from studio.api.studio_sessions import bind_context, get_or_create

    try:
        sess = get_or_create(body.session_id, owner=owner)
    except KeyError as exc:
        raise HTTPException(410, "Session expired. Start a new investigation.") from exc
    bound = bind_context(
        sess,
        field=body.field,
        policy=body.policy,
        region_id=body.region_id,
        run_id=body.run_id or body.evaluation_run_id,
        client_replay_state=body.replay_state,
        client_lock_verified=body.target_lock_verified,
        planning_mode=body.planning_mode,
    )
    from studio.api.synthetic_demo import is_synthetic_field
    bound["experiment_id"] = "synthetic_demo" if is_synthetic_field(bound["field_id"] or "") else bound["run_id"]
    return sess, bound


def _agent_history_id(sess, bound):
    mode = "prospective" if bound["planning_mode"] else "retrospective"
    scope = hashlib.sha256(json.dumps([bound["field_id"], bound["policy_id"], bound["run_id"], mode]).encode()).hexdigest()[:16]
    return f"{sess.session_id}:{scope}"


class UnlockClaudeBody(BaseModel):
    access_code: Any = None  # Avoid reflecting invalid credentials in validation errors.


@app.post("/api/auth/unlock-claude")
def unlock_claude(body: UnlockClaudeBody, request: Request) -> dict[str, Any]:
    """Verify judge access code server-side. Client keeps bearer in memory only."""
    from studio.api.access_control import (
        access_status,
        note_unlock_failure,
        public_claude_enabled,
        require_secure_credentials,
        verify_access_code,
    )
    from studio.api.claude_agent import claude_configured
    from studio.api import spend_ledger

    require_secure_credentials(request)
    if not public_claude_enabled() or not claude_configured():
        raise HTTPException(403, "Claude is disabled on this deployment.")
    # Validate credentials BEFORE expensive ledger/DB initialization
    if not isinstance(body.access_code, str) or len(body.access_code) > 256 or not verify_access_code(body.access_code):
        try:
            note_unlock_failure(request)
        except HTTPException:
            raise
        raise HTTPException(401, "Invalid or revoked access code.")
    # Public Claude requires durable Postgres — never unlock on SQLite-only or failed DB
    if spend_ledger.require_postgres_for_public_claude() and not spend_ledger.postgres_ready_for_claude():
        raise HTTPException(503, "Spend ledger Postgres unavailable — Claude remains locked (fail-closed).")
    if not spend_ledger.ledger_available():
        raise HTTPException(503, "Spend ledger unavailable — Claude remains locked (fail-closed).")
    return {
        "status": "ok",
        "unlocked": True,
        "auth_mechanism": "bearer_judge_token",
        "access": access_status(),
        "spend": spend_ledger.spending_status(),
    }


@app.post("/api/auth/lock-claude")
def lock_claude(request: Request) -> dict[str, Any]:
    from studio.api.studio_sessions import discard_studio_session

    sid = request.headers.get("x-studio-session")
    if sid:
        try:
            discard_studio_session(sid, owner=_owner(request))
        except PermissionError as exc:
            raise HTTPException(403, "Session ownership mismatch.") from exc
    return {"status": "ok", "unlocked": False, "note": "Discard in-memory bearer on the client."}


@app.post("/api/agent/ask")
def agent_ask(body: AgentAsk, request: Request) -> dict[str, Any]:
    from studio.api.access_control import require_claude_access

    # Authenticate / gate Claude before allocating studio session work
    auth = request.headers.get("authorization")
    gate = require_claude_access(request, auth, force_offline=body.force_offline)
    ident = _owner(request)
    rid = body.run_id or body.evaluation_run_id
    try:
        sess, bound = _bind_agent_session(body, owner=ident)
    except PermissionError as exc:
        raise HTTPException(403, "Session ownership mismatch.") from exc
    # Claude only when judge-authenticated; otherwise force offline fallback
    force_offline = body.force_offline or not gate.get("claude_allowed")
    try:
        out = answer_with_claude_or_fallback(
            body.question,
            field=bound["field_id"] or body.field,
            policy=bound["policy_id"] or body.policy,
            region_id=bound["region_id"] or body.region_id,
            run_id=rid,
            session_id=_agent_history_id(sess, bound),
            force_offline=force_offline,
            review=body.review,
            light=body.light,
            model=body.model,
            replay_state=bound["replay_state"],
            target_lock_verified=bound["target_lock_verified"],
            planning_mode=bound["planning_mode"],
            request_id=body.request_id,
            identity=ident,
        )
    except RuntimeError as exc:
        from studio.api.claude_agent import _spend_error_for_client

        code, msg = _spend_error_for_client(exc)
        raise HTTPException(402 if "budget" in code or "spend" in code else 503, msg) from exc
    out["session"] = bound
    out["experiment_id"] = bound["experiment_id"]
    out["access"] = {k: gate[k] for k in ("claude_allowed", "reason", "judge_authenticated") if k in gate}
    return out


@app.post("/api/agent/stream")
def agent_stream(body: AgentAsk, request: Request) -> StreamingResponse:
    """SSE stream of Claude investigation events (text, tools, ui_action, final)."""
    from studio.api.access_control import require_claude_access

    auth = request.headers.get("authorization")
    # Authenticate before allocating scientific session / streaming work
    gate = require_claude_access(request, auth, force_offline=body.force_offline, strict=True)
    if not gate.get("claude_allowed"):
        raise HTTPException(
            401,
            "Streaming Claude requires public Claude enabled and Authorization: Bearer <JUDGE_ACCESS_TOKEN>. "
            "Use /api/agent/ask for offline fallback, or unlock via /api/auth/unlock-claude.",
        )
    ident = _owner(request)
    rid = body.run_id or body.evaluation_run_id
    try:
        sess, bound = _bind_agent_session(body, owner=ident)
    except PermissionError as exc:
        raise HTTPException(403, "Session ownership mismatch.") from exc

    def gen():
        yield f"event: session\ndata: {json.dumps(bound)}\n\n"
        for item in claude_stream(
            body.question,
            field=bound["field_id"] or body.field,
            policy=bound["policy_id"] or body.policy,
            region_id=bound["region_id"] or body.region_id,
            run_id=rid,
            session_id=_agent_history_id(sess, bound),
            model=body.model,
            review=body.review,
            light=body.light,
            replay_state=bound["replay_state"],
            target_lock_verified=bound["target_lock_verified"],
            planning_mode=bound["planning_mode"],
            request_id=body.request_id,
            identity=ident,
        ):
            event = item.get("event", "message")
            # Never stream raw thinking content to the public UI
            if event in ("thinking_delta", "thinking"):
                continue
            if event == "final":
                item["data"]["experiment_id"] = bound["experiment_id"]
            data = json.dumps(item.get("data"), default=str)
            yield f"event: {event}\ndata: {data}\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


@app.post("/api/agent/cancel")
def agent_cancel(body: AgentCancel, request: Request) -> dict[str, Any]:
    from studio.api.access_control import identity_key

    auth = request.headers.get("authorization")
    ident = identity_key(request, auth)
    if not body.session_id:
        raise HTTPException(400, "An investigation session is required.")
    _owned_session(request, body.session_id)
    ok = cancel_request(body.request_id, identity=ident, session_id=body.session_id)
    return {"cancelled": ok, "request_id": body.request_id, "owner_bound": True}


@app.get("/api/datasets/status")
def datasets_status() -> dict[str, Any]:
    from studio.api.deployment_profile import dataset_availability
    from studio.api.synthetic_demo import APPROVED_SPECIMENS

    deploy = dataset_availability()
    pkgs = []
    for s in APPROVED_SPECIMENS:
        pkgs.append(
            {
                "id": s["id"],
                "catalog_id": s["catalog_id"],
                "private": False,
                "available": True,
                "synthetic": True,
                "seed": s["seed"],
                "scenario": s["scenario"],
            }
        )
    for fid, st in deploy["real_fields"].items():
        pkgs.append(
            {
                "id": fid,
                "private": True,
                "available": st["available"],
                "synthetic": False,
                "reason": st["reason"],
                # Never expose absolute filesystem paths on public endpoints
            }
        )
    return {
        "packages": pkgs,
        "public_demo": "synthetic_demo",
        "deployment_profile": deploy["profile"],
        "default_field_id": deploy["default_field_id"],
        "sponsor_data_in_public_release": False,
        "note": deploy["note"],
    }


# Optional single-process Studio serve (Docker / demo)
_STATIC = PROJECT_ROOT / "studio" / "web" / "dist"
if os.environ.get("MICROSCIENTIST_SERVE_STATIC") == "1" and _STATIC.is_dir():
    app.mount("/assets", StaticFiles(directory=_STATIC / "assets"), name="assets")

    @app.get("/")
    def spa_index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    @app.get("/{full_path:path}")
    def spa_fallback(full_path: str) -> FileResponse:
        if full_path.startswith("api/"):
            raise HTTPException(404)
        candidate = _STATIC / full_path
        if candidate.is_file() and _STATIC in candidate.resolve().parents:
            return FileResponse(candidate)
        return FileResponse(_STATIC / "index.html")
