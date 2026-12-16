"""Claude scientific agent: multi-step tool use, streaming, spend limits, UI actions.

Deterministic tools remain authoritative for numbers. Claude plans investigations and
explains evidence. Falls back to the offline engine on any failure.
Never uploads imagery or spectral cubes to Anthropic.
"""
from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Generator, Iterable, List, Optional, Set, Tuple

from microscientist_core.config import PROJECT_ROOT
from studio.api import agent as det
from studio.api.experiments import get_run, list_experiments

# Official Anthropic Platform pricing (USD / million tokens) as of docs retrieval 2026-12.
# Source: https://platform.claude.com/docs/en/about-claude/pricing
# tuple = (input, output, cache_write_5m, cache_hit)
_MODEL_RATES: Dict[str, Tuple[float, float, float, float]] = {
    "claude-sonnet-5-5": (2.0, 10.0, 2.50, 0.10),
    "claude-opus-5-5": (4.0, 20.0, 5.0, 0.20),
    "claude-haiku-5-5": (0.10, 0.50, 0.125, 0.01),
    "claude-fable-5-2": (8.0, 40.0, 10.0, 0.20),
}
# Legacy alias used by estimate_cost_usd callers
_DEFAULT_RATES = {k: (v[0], v[1]) for k, v in _MODEL_RATES.items()}

APPROVED_MODELS = (
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
    "claude-fable-5-2",
)

# Public connected deployment: only the default Sonnet model unless explicitly expanded
PUBLIC_DEFAULT_MODEL = "claude-sonnet-5-5"

VALID_PAGES = {
    "/",
    "/datasets",
    "/discovery",
    "/planner",
    "/evaluation",
    "/replay",
    "/scientist",
    "/reports",
    "/settings",
}
VALID_FIELDS = {
    "brass_eval",
    "polymer_fine",
    "wire_60um",
    "synthetic_demo",
    "synth_composition",
    "synth_mixed",
    "synth_noise",
    "synth_missing_bsd",
    "synth_partial_afm",
}
VALID_POLICIES = {
    "B0_random",
    "B1_se_contrast",
    "B2_se_gradient",
    "B3_se_texture",
    "B4_bsd_sum",
    "B5_bsd_diffmag",
    "M1_quadrant_evidence",
    "M2_reliability_fusion",
}
VALID_CHANNELS = {"se", "gmag", "qsum", "bsd", "afm", "eds"}
VALID_REPLAY = {"survey", "locked", "revealed"}
SCORING_ONLY_CHANNELS = {"afm"}  # never expose during prospective survey/locked

SYSTEM_PROMPT = """You are the MicroScientist AI scientific agent for correlative microscopy \
measurement planning (Challenge 1.22).

Rules:
1. Use tools for every numeric claim. Never invent coverages, correlations, or hashes.
2. Cite artifact names returned by tools (CSV/JSON paths, run_id).
3. Honor reliability labels exactly: LIMITED, NA, BLOCKED, DECLARED_EQUIVALENCE.
4. M1_quadrant_evidence ≡ B5_bsd_diffmag by shared Gmag map — not independent methods.
5. M2 is equal-weight fusion of scaled survey maps — not calibrated uncertainty / Bayesian IG.
6. Placement is conditional nominal stage replay; validated primary registration is NA.
7. Directional geometry is BLOCKED; quantitative EDS Cu/Zn proxy is NA.
8. Never request raw sponsor imagery, TIFF bytes, or spectral cubes. Tools return metadata only.
9. Prefer multi-step investigation with several tools before concluding.
10. For UI focus (page/field/policy/ROI/channel/charts), call ui_workspace_action with allowlisted values.
11. Respect server-side lock: AFM/scoring reveal only when replay_state=revealed and target lock is verified. Never claim unlock authority.
12. Clearly separate validated measurements, conditional nominal results, hypotheses, and follow-ups.
13. If evidence is insufficient, abstain explicitly.
"""

# Bind cancellation to the server session, independently of the scoped chat history.
_CANCEL: Dict[str, Tuple[threading.Event, str, str]] = {}
_CANCEL_LOCK = threading.Lock()


def _env_bool(name: str, default: bool = False) -> bool:
    v = os.environ.get(name)
    if v is None:
        return default
    return v.strip().lower() in ("1", "true", "yes", "on")


def load_project_dotenv() -> Path:
    path = PROJECT_ROOT / ".env"
    try:
        from dotenv import load_dotenv

        load_dotenv(path)
    except Exception:  # noqa: BLE001
        pass
    return path


def claude_configured() -> bool:
    """True when a server-side API key is present and offline mode is not forced.

    Actual public Claude *use* still requires MICROSCIENTIST_PUBLIC_CLAUDE=1 and
    a valid JUDGE_ACCESS_TOKEN Bearer (see studio.api.access_control).
    """
    if _env_bool("MICROSCIENTIST_AI_OFFLINE"):
        return False
    if os.environ.get("AI_PROVIDER", "anthropic").strip().lower() not in ("anthropic", "claude"):
        return False
    key = os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("CLAUDE_API_KEY")
    return bool(key and key.strip())


def primary_model() -> str:
    return os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5").strip()


def review_model() -> str:
    return os.environ.get("ANTHROPIC_REVIEW_MODEL", "claude-opus-5-5").strip()


def fast_model() -> str:
    return os.environ.get("ANTHROPIC_FAST_MODEL", "claude-haiku-5-5").strip()


def public_model_allowlist() -> Tuple[str, ...]:
    """Public deployments restrict to the default model unless AI_PUBLIC_EXTRA_MODELS is set."""
    profile = os.environ.get("MICROSCIENTIST_DEPLOYMENT_PROFILE", "").strip().lower()
    public = profile in ("public_connected", "public", "render") or os.environ.get(
        "MICROSCIENTIST_PUBLIC_CLAUDE", ""
    ).strip().lower() in ("1", "true", "yes", "on")
    if not public:
        return APPROVED_MODELS
    extra = [
        m.strip()
        for m in os.environ.get("AI_PUBLIC_EXTRA_MODELS", "").split(",")
        if m.strip() and m.strip() in APPROVED_MODELS and m.strip() in _MODEL_RATES
    ]
    allowed = [PUBLIC_DEFAULT_MODEL] + [m for m in extra if m != PUBLIC_DEFAULT_MODEL]
    return tuple(allowed)


def resolve_model(requested: Optional[str], *, review: bool = False, light: bool = False) -> str:
    allow = public_model_allowlist()
    if requested:
        if requested in allow:
            return requested
        # Reject unapproved/unpriced public models rather than silently upgrading
        if requested in APPROVED_MODELS and requested not in allow:
            return allow[0]
    if review and review_model() in allow:
        return review_model()
    if light and fast_model() in allow:
        return fast_model()
    m = primary_model()
    if m in allow:
        return m
    return allow[0] if allow else PUBLIC_DEFAULT_MODEL


def max_tool_rounds() -> int:
    try:
        return max(1, min(10, int(os.environ.get("AI_MAX_TOOL_ROUNDS", "4"))))
    except ValueError:
        return 4


def max_output_tokens() -> int:
    try:
        return max(256, min(8192, int(os.environ.get("AI_MAX_OUTPUT_TOKENS", "1024"))))
    except ValueError:
        return 1024


def session_spend_limit_usd() -> float:
    try:
        return max(0.0, float(os.environ.get("AI_SESSION_SPEND_LIMIT_USD", "0.50")))
    except ValueError:
        return 0.50


def request_spend_limit_usd() -> float:
    try:
        return max(0.0, float(os.environ.get("AI_REQUEST_SPEND_LIMIT_USD", "0.10")))
    except ValueError:
        return 0.10


def _rates_for(model: str) -> Tuple[float, float, float, float]:
    if model in _MODEL_RATES:
        return _MODEL_RATES[model]
    for k, v in _MODEL_RATES.items():
        if any(part in model for part in ("sonnet", "opus", "haiku", "fable") if part in k):
            return v
    # Unknown model: fail closed to Sonnet 5.5 official rates (do not invent cheaper)
    return _MODEL_RATES[PUBLIC_DEFAULT_MODEL]


def estimate_cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    """Base input+output estimate (no cache categories)."""
    inp_m, out_m, _cw, _ch = _rates_for(model)
    return (max(0, input_tokens) / 1e6) * inp_m + (max(0, output_tokens) / 1e6) * out_m


def estimate_conservative_round_usd(model: str, input_tokens: int, max_output_tokens: int) -> float:
    """Conservative upper bound: price all input at 5m cache-write rate + full max output.

    Cache-write (5m) is the highest Anthropic input-adjacent rate for a fresh context.
    Does not use an arbitrary multiplier.
    """
    if model not in _MODEL_RATES and model not in APPROVED_MODELS:
        raise RuntimeError("model_pricing_unverified")
    _inp, out_m, cache_write_5m, _hit = _rates_for(model)
    inp = max(0, int(input_tokens))
    out = max(0, int(max_output_tokens))
    return (inp / 1e6) * cache_write_5m + (out / 1e6) * out_m


def estimate_message_tokens(
    *,
    system_prompt: str,
    tools: Any,
    messages: List[Dict[str, Any]],
) -> int:
    """Conservative token bound from serialized prompt/tools/messages (≈ chars/3 + overhead)."""
    import json as _json

    chunks: List[str] = [system_prompt or ""]
    try:
        chunks.append(_json.dumps(tools, default=str))
    except Exception:
        chunks.append(str(tools)[:50000])
    for msg in messages or []:
        try:
            chunks.append(_json.dumps(msg, default=str))
        except Exception:
            chunks.append(str(msg)[:20000])
    text = "\n".join(chunks)
    # chars/3 is a conservative overestimate vs ~chars/4 for English
    return max(256, (len(text) + 2) // 3 + 256)


def agent_status() -> Dict[str, Any]:
    load_project_dotenv()
    configured = claude_configured()
    return {
        "provider": "anthropic" if configured else "offline",
        "claude_configured": configured,
        "offline_forced": _env_bool("MICROSCIENTIST_AI_OFFLINE"),
        "approved_models": list(public_model_allowlist()),
        "approved_models_catalog": list(APPROVED_MODELS),
        "primary_model": primary_model() if configured else None,
        "review_model": review_model() if configured else None,
        "fast_model": fast_model() if configured else None,
        "default_model": resolve_model(None),
        "pricing_source": "https://platform.claude.com/docs/en/about-claude/pricing",
        "max_tool_rounds": max_tool_rounds(),
        "max_output_tokens": max_output_tokens(),
        "session_spend_limit_usd": session_spend_limit_usd(),
        "request_spend_limit_usd": request_spend_limit_usd(),
        "deterministic_fallback": True,
        "api_key_exposed_to_frontend": False,
        "image_upload_to_anthropic": False,
    }


def register_request(request_id: Optional[str] = None, *, identity: str = "", session_id: str = "") -> str:
    rid = request_id or str(uuid.uuid4())
    with _CANCEL_LOCK:
        existing = _CANCEL.get(rid)
        if existing is not None:
            raise RuntimeError("duplicate_active_request_id")
        _CANCEL[rid] = (threading.Event(), identity or "", session_id)
    return rid


def cancel_request(request_id: str, *, identity: Optional[str] = None, session_id: str = "") -> bool:
    """Cancel only when the caller identity owns the request."""
    with _CANCEL_LOCK:
        entry = _CANCEL.get(request_id)
        if not entry:
            return False
        ev, owner, sid = entry
        if sid != session_id or not owner or identity is None or owner != identity:
            return False
        ev.set()
        return True


def is_cancelled(request_id: Optional[str]) -> bool:
    if not request_id:
        return False
    with _CANCEL_LOCK:
        entry = _CANCEL.get(request_id)
        return bool(entry and entry[0].is_set())


def clear_request(request_id: Optional[str]) -> None:
    if not request_id:
        return
    with _CANCEL_LOCK:
        _CANCEL.pop(request_id, None)


def _block_type(block: Any) -> str:
    if isinstance(block, dict):
        return str(block.get("type") or "")
    return str(getattr(block, "type", "") or "")


def extract_text_from_content(content: Iterable[Any]) -> str:
    parts: List[str] = []
    for block in content or []:
        if _block_type(block) == "text":
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", None)
            if text:
                parts.append(str(text))
    return "\n".join(parts).strip()


def extract_thinking_from_content(content: Iterable[Any]) -> List[str]:
    out: List[str] = []
    for block in content or []:
        if _block_type(block) in ("thinking", "redacted_thinking"):
            if isinstance(block, dict):
                val = block.get("thinking") or block.get("data") or ""
            else:
                val = getattr(block, "thinking", None) or getattr(block, "data", None) or ""
            if val:
                out.append(str(val))
    return out


def content_to_api_dicts(content: Iterable[Any]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for block in content or []:
        t = _block_type(block)
        if t == "text":
            text = block.get("text") if isinstance(block, dict) else getattr(block, "text", "")
            out.append({"type": "text", "text": text or ""})
        elif t == "tool_use":
            if isinstance(block, dict):
                out.append(
                    {
                        "type": "tool_use",
                        "id": block["id"],
                        "name": block["name"],
                        "input": block.get("input") or {},
                    }
                )
            else:
                out.append(
                    {
                        "type": "tool_use",
                        "id": block.id,
                        "name": block.name,
                        "input": getattr(block, "input", {}) or {},
                    }
                )
        elif t == "thinking":
            if isinstance(block, dict):
                item = {"type": "thinking", "thinking": block.get("thinking") or ""}
                if "signature" in block:
                    item["signature"] = block["signature"]
                out.append(item)
            else:
                item = {"type": "thinking", "thinking": getattr(block, "thinking", "") or ""}
                sig = getattr(block, "signature", None)
                if sig:
                    item["signature"] = sig
                out.append(item)
    return out


def _field_enum() -> List[str]:
    return sorted(VALID_FIELDS)


def _policy_enum() -> List[str]:
    return sorted(VALID_POLICIES)


TOOL_DEFINITIONS: List[Dict[str, Any]] = [
    {
        "name": "list_datasets",
        "description": "List available fields/datasets and local package availability (no private paths exposed beyond ids).",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "inspect_channel",
        "description": "Metadata for a survey/scoring channel. Never returns image bytes.",
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": _field_enum()},
                "channel": {"type": "string", "enum": sorted(VALID_CHANNELS)},
            },
            "required": ["field", "channel"],
        },
    },
    {
        "name": "inspect_roi",
        "description": "Inspect a locked ROI window metrics and recommendation record.",
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": _field_enum()},
                "policy": {"type": "string", "enum": _policy_enum()},
                "region_id": {"type": "string"},
            },
        },
    },
    {
        "name": "find_candidate_regions",
        "description": "List locked prospective candidate windows for field/policy from targets.csv.",
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": _field_enum()},
                "policy": {"type": "string", "enum": _policy_enum()},
                "limit": {"type": "integer", "minimum": 1, "maximum": 25},
            },
            "required": ["field"],
        },
    },
    {
        "name": "compare_policies",
        "description": "Compare frozen policy coverages for a field from baseline_comparison.csv.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
            "required": ["field"],
        },
    },
    {
        "name": "analyze_geometry",
        "description": "Geometry comparison rows; directional claims remain BLOCKED.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
        },
    },
    {
        "name": "analyze_elemental_evidence",
        "description": "EDS / elemental evidence status. Quantitative Cu/Zn proxy is NA.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
            "required": ["field"],
        },
    },
    {
        "name": "check_registration",
        "description": "Registration status and limitations for the active field/run.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
            "required": ["field"],
        },
    },
    {
        "name": "recommend_measurement",
        "description": "Post-selection modality recommendations for locked ROIs (hypotheses, not validated accuracy).",
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": _field_enum()},
                "policy": {"type": "string", "enum": _policy_enum()},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["field"],
        },
    },
    {
        "name": "evaluate_budget",
        "description": "Budget sensitivity K=1…5 for frozen ranked sequences.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
            "required": ["field"],
        },
    },
    {
        "name": "get_random_distribution",
        "description": "Random policy coverage distribution (median, p05, p95) and primary B0.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
            "required": ["field"],
        },
    },
    {
        "name": "get_registration_sensitivity",
        "description": "Prespecified registration displacement sensitivity rows.",
        "input_schema": {
            "type": "object",
            "properties": {"field": {"type": "string", "enum": _field_enum()}},
            "required": ["field"],
        },
    },
    {
        "name": "get_provenance",
        "description": "Run provenance: protocol/parameter freeze hashes and limitations.",
        "input_schema": {"type": "object", "properties": {}},
    },
    {
        "name": "reveal_recorded_measurement",
        "description": (
            "Reveal held-out recorded measurement metadata only when the server reports "
            "replay_state=revealed AND target_lock_verified=true. Never returns image bytes. "
            "Agents cannot authorize unlock."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": _field_enum()},
                "region_id": {"type": "string"},
            },
            "required": ["field"],
        },
    },
    {
        "name": "generate_scientific_report",
        "description": "Assemble a short evidence report from already-fetched tool results and frozen tables for the field.",
        "input_schema": {
            "type": "object",
            "properties": {
                "field": {"type": "string", "enum": _field_enum()},
                "focus": {"type": "string"},
            },
            "required": ["field"],
        },
    },

    {
        "name": "start_investigation",
        "description": "Start a sequential adaptive investigation session (synthetic or exploratory real). Offline acquisition replay — not live microscope control. Numerical proposals come from the scientific engine — Claude coordinates and explains only.",
        "input_schema": {
            "type": "object",
            "properties": {
                "field_id": {"type": "string"},
                "budget_k": {"type": "integer", "minimum": 1, "maximum": 10},
                "seed": {"type": "integer"},
            },
        },
    },
    {
        "name": "inspect_available_evidence",
        "description": "Summarize survey-only evidence and budget state for the adaptive session (no AFM reveal).",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "propose_next_measurement",
        "description": "Propose the next region via GP-UCB without revealing AFM. Engine computes the decision; do not invent coordinates.",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "inspect_prediction",
        "description": "Inspect GP predictive mean sample on candidates.",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "inspect_uncertainty",
        "description": "Inspect GP predictive uncertainty on candidates.",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "lock_measurement",
        "description": "Server-side lock of the pending proposal before reveal.",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "reveal_recorded_observation",
        "description": "Reveal local AFM relief for the locked proposal only (server enforces lock).",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "update_scientific_model",
        "description": "Refresh GP posterior summary after observations.",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "summarize_investigation",
        "description": "Summarize adaptive investigation steps and observations.",
        "input_schema": {"type": "object", "properties": {"session_id": {"type": "string"}}},
    },
    {
        "name": "ui_workspace_action",
        "description": (
            "Validated Studio UI action: navigate page, set field/policy/region/channel/replay, "
            "or show_chart (baseline|random|budget|geometry)."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "page": {"type": "string", "enum": sorted(VALID_PAGES)},
                "field": {"type": "string", "enum": _field_enum()},
                "policy": {"type": "string", "enum": _policy_enum()},
                "region_id": {"type": "string"},
                "channel": {"type": "string", "enum": sorted(VALID_CHANNELS)},
                "replay_mode": {"type": "string", "enum": sorted(VALID_REPLAY)},
                "show_chart": {
                    "type": "string",
                    "enum": ["baseline", "random", "budget", "geometry", "vs_random"],
                },
                "clear_region": {"type": "boolean"},
            },
        },
    },
]


@dataclass
class ToolContext:
    run_id: Optional[str]
    field: Optional[str]
    policy: Optional[str]
    region_id: Optional[str]
    replay_state: str = "survey"
    target_lock_verified: bool = False
    planning_mode: bool = False  # prospective planning — withhold evaluation metrics
    adaptive_session_id: Optional[str] = None
    tables: Dict[str, Any] = field(default_factory=dict)
    run: Any = None
    ui_actions: List[Dict[str, Any]] = field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = field(default_factory=list)


def _tool_list_datasets(ctx: ToolContext) -> Dict[str, Any]:
    from studio.api.synthetic_demo import is_synthetic_field, synthetic_field_catalog

    fields = [
        {
            "id": "brass_eval",
            "material": "brass",
            "has_bsd": True,
            "registration": "LIMITED",
            "eds_quantitative": False,
            "validated_instrument_registration": False,
        },
        {
            "id": "polymer_fine",
            "material": "polymer",
            "has_bsd": True,
            "registration": "LIMITED",
            "eds_quantitative": False,
            "validated_instrument_registration": False,
        },
        {
            "id": "wire_60um",
            "material": "wire",
            "has_bsd": False,
            "registration": "LIMITED",
            "eds_quantitative": False,
            "validated_instrument_registration": False,
        },
    ]
    for s in synthetic_field_catalog():
        fields.append(
            {
                "id": s["id"],
                "label": s["label"],
                "survey_channels": _survey_channels(s),
                "material": "synthetic",
                "has_bsd": s["has_bsd"],
                "registration": "SYNTHETIC_KNOWN",
                "eds_quantitative": False,
                "public": True,
                "seed": s.get("seed"),
                "validated_instrument_registration": False,
                "note": "Known generator geometry — not validated real registration",
            }
        )
    experiments = [
        {"run_id": e["run_id"], "scientific_status": e["scientific_status"], "default": e["default"]}
        for e in list_experiments()
    ]
    return {
        "tool": "list_datasets",
        "active_run_id": "synthetic_demo" if is_synthetic_field(ctx.field or "") else (ctx.run.run_id if ctx.run else None),
        "evaluation_run_id": ctx.run.run_id if ctx.run else None,
        "active_field": ctx.field,
        "active_policy": ctx.policy,
        "fields": fields,
        "experiments": experiments,
        "sponsor_imagery_upload": False,
    }


def _tool_inspect_channel(ctx: ToolContext, field: str, channel: str) -> Dict[str, Any]:
    replay = ctx.replay_state or "survey"
    if channel in SCORING_ONLY_CHANNELS and replay in ("survey", "locked"):
        return {
            "tool": "inspect_channel",
            "field": field,
            "channel": channel,
            "status": "WITHHELD",
            "reason": "Scoring-only reference withheld during prospective survey/locked replay",
            "replay_state": replay,
            "image_bytes_returned": False,
        }
    mods = det.tool_get_available_modalities(field)
    from studio.api.synthetic_demo import is_synthetic_field

    available = bool(mods["bsd"]) if channel in ("gmag", "bsd", "qsum") else channel in ("se", "afm")
    if channel == "eds":
        return {
            "tool": "inspect_channel",
            "field": field,
            "channel": channel,
            "available": bool(mods.get("eds_intensity_maps")),
            "quantitative_proxy": "NA",
            "image_bytes_returned": False,
            "note": "Uncalibrated intensity maps may exist locally; not validated composition",
        }
    return {
        "tool": "inspect_channel",
        "field": field,
        "channel": channel,
        "available": available,
        "registration": "SYNTHETIC_KNOWN" if is_synthetic_field(field) else "LIMITED",
        "image_bytes_returned": False,
        "modalities": mods,
        "preview_endpoint_hint": f"/api/preview/{field}/{channel}" if available else None,
        "note": "Metadata only — Studio renders previews locally; nothing uploaded to Anthropic",
    }


def _tool_find_candidates(ctx: ToolContext, field: str, policy: Optional[str], limit: int) -> Dict[str, Any]:
    from studio.api.synthetic_demo import is_synthetic_field, select_synthetic_windows

    # Bind to the authorized active specimen/policy from the tool context
    if ctx.field:
        field = ctx.field
    else:
        field = field or "synthetic_demo"
    if ctx.policy:
        policy = ctx.policy
    else:
        policy = policy or "M2_reliability_fusion"
    if is_synthetic_field(field):
        selected = select_synthetic_windows(field, policy, k=min(5, max(1, int(limit))))
        rows = selected["windows"][:limit]
        return {
            "tool": "find_candidate_regions",
            "field": field,
            "policy": selected.get("policy", policy),
            "status": selected.get("status", "unavailable"),
            "candidates": rows,
            "synthetic": True,
            "seed": selected.get("seed"),
            "scenario": selected.get("scenario"),
            "requested_K": selected.get("requested_K"),
            "selected_targets": selected.get("selected_targets"),
            "available_targets": selected.get("eligible_targets"),
            "completed_observations": selected.get("completed_observations", 0),
            "reason": selected.get("reason"),
            "workspace_field": ctx.field,
        }
    targets_path = ctx.run.prospective_dir / "targets.csv"
    if not targets_path.is_file():
        return {"tool": "find_candidate_regions", "status": "unavailable", "field": field, "policy": policy}
    rows = det._csv(targets_path)
    out = [r for r in rows if r.get("field") == field and r.get("policy") == policy][:limit]
    return {
        "tool": "find_candidate_regions",
        "field": field,
        "policy": policy,
        "status": "ok" if out else "unavailable",
        "candidates": out,
        "artifact": str(targets_path.relative_to(PROJECT_ROOT)),
        "m1_equivalent_to_b5": policy in ("M1_quadrant_evidence", "B5_bsd_diffmag"),
    }


def _tool_recommend(ctx: ToolContext, field: str, policy: Optional[str], limit: int) -> Dict[str, Any]:
    policy = policy or ctx.policy
    recs = ctx.tables.get("recs") or []
    if isinstance(recs, list):
        filtered = [r for r in recs if r.get("field") == field]
        if policy:
            filtered = [r for r in filtered if r.get("policy") == policy]
    else:
        filtered = []
    filtered = filtered[:limit]
    return {
        "tool": "recommend_measurement",
        "field": field,
        "policy": policy,
        "recommendations": filtered,
        "note": "Post-selection modality hypotheses — not validated AFM/EDS accuracy",
        "reliability": "LIMITED",
    }


def _tool_elemental(field: str) -> Dict[str, Any]:
    return {
        "tool": "analyze_elemental_evidence",
        "field": field,
        "eds_quantitative_proxy": "NA",
        "status": "NA",
        "note": (
            "Insufficient development support to freeze a Cu/Zn threshold. "
            "Intensity maps are not validated composition."
        ),
        "intensity_maps_may_exist_locally": det.tool_get_available_modalities(field)["eds_intensity_maps"],
    }


def _tool_check_registration(ctx: ToolContext, field: str) -> Dict[str, Any]:
    from studio.api.synthetic_demo import is_synthetic_field

    field = field or ctx.field or ""
    if is_synthetic_field(field):
        return {
            "tool": "check_registration",
            "field": field,
            "registration": "SYNTHETIC_KNOWN",
            "validated_primary": "NA",
            "validated_instrument_registration": False,
            "sync_navigation": False,
            "note": (
                "Synthetic specimen uses known generator geometry for demonstration. "
                "This is not validated instrument registration and must not be confused with LIMITED real-field overlays."
            ),
        }
    if ctx.planning_mode:
        return {
            "tool": "check_registration",
            "field": field,
            "registration": "LIMITED",
            "validated_primary": "NA",
            "note": "Retrospective sensitivity scores withheld during prospective planning",
        }
    sens = det.tool_get_registration_sensitivity(ctx.tables, field)
    return {
        "tool": "check_registration",
        "field": field,
        "registration": "LIMITED",
        "validated_primary": "NA",
        "validated_instrument_registration": False,
        "sync_navigation": False,
        "sensitivity_rows_sample": (sens.get("rows") or [])[:8],
        "note": sens.get("note"),
        "artifact": "registration_sensitivity.csv",
    }


def _tool_reveal(ctx: ToolContext, field: str, region_id: Optional[str]) -> Dict[str, Any]:
    allowed = ctx.replay_state == "revealed" and bool(ctx.target_lock_verified)
    if not allowed:
        return {
            "tool": "reveal_recorded_measurement",
            "status": "WITHHELD",
            "reason": (
                "Server-side reveal denied: requires verified target lock and replay_state=revealed "
                "(agent cannot force unlock)"
            ),
            "replay_state": ctx.replay_state,
            "target_lock_verified": bool(ctx.target_lock_verified),
            "image_bytes_returned": False,
        }
    insp = det.tool_inspect_region(ctx.tables, field, ctx.policy, region_id or ctx.region_id)
    return {
        "tool": "reveal_recorded_measurement",
        "status": "metadata_only",
        "field": field,
        "region": insp,
        "placement": "LIMITED",
        "image_bytes_returned": False,
        "note": "Held-out AFM metadata after lock; Studio may show local preview — not uploaded to Anthropic",
        "ui_hint": {"page": "/replay", "channel": "afm", "replay_mode": "revealed"},
    }


def _tool_report(ctx: ToolContext, field: str, focus: Optional[str]) -> Dict[str, Any]:
    policies = det.tool_compare_policies(ctx.tables, field)
    rand = det.tool_get_random_distribution(ctx.tables, field)
    geom = det.tool_get_geometry_results(ctx.tables, field)
    return {
        "tool": "generate_scientific_report",
        "field": field,
        "focus": focus,
        "run_id": ctx.run.run_id if ctx.run else None,
        "policy_evidence": policies,
        "random_evidence": rand,
        "geometry_status": "BLOCKED_DIRECTIONAL",
        "geometry_rows": geom.get("rows"),
        "registration": "LIMITED",
        "eds_proxy": "NA",
        "citations": [
            "baseline_comparison.csv",
            "random_policy_results.csv",
            "geometry_comparison.csv",
            f"run_id={ctx.run.run_id if ctx.run else None}",
        ],
        "limitations": list(ctx.run.known_limitations[:6]) if ctx.run else [],
    }


def _validate_ui_action(raw: Dict[str, Any]) -> Dict[str, Any]:
    action: Dict[str, Any] = {"tool": "ui_workspace_action", "accepted": [], "rejected": []}
    applied: Dict[str, Any] = {}

    def accept(key: str, value: Any, allow: Set[str]) -> None:
        if value is None:
            return
        if value in allow:
            applied[key] = value
            action["accepted"].append(key)
        else:
            action["rejected"].append({key: value, "reason": "not in allowlist"})

    accept("page", raw.get("page"), VALID_PAGES)
    accept("field", raw.get("field"), VALID_FIELDS)
    accept("policy", raw.get("policy"), VALID_POLICIES)
    accept("channel", raw.get("channel"), VALID_CHANNELS)
    accept("replay_mode", raw.get("replay_mode"), VALID_REPLAY)
    accept(
        "show_chart",
        raw.get("show_chart"),
        {"baseline", "random", "budget", "geometry", "vs_random"},
    )

    if raw.get("clear_region"):
        applied["clear_region"] = True
        action["accepted"].append("clear_region")
    elif raw.get("region_id"):
        rid = str(raw["region_id"])
        if 1 <= len(rid) <= 200 and "\n" not in rid:
            applied["region_id"] = rid
            action["accepted"].append("region_id")
        else:
            action["rejected"].append({"region_id": rid, "reason": "invalid format"})

    # AFM channel during survey is not applied as a silent leak — mark rejected
    if applied.get("channel") in SCORING_ONLY_CHANNELS and applied.get("replay_mode", "survey") in (
        "survey",
        "locked",
    ):
        if raw.get("replay_mode") != "revealed" and applied.get("page") != "/replay":
            action["rejected"].append(
                {"channel": applied["channel"], "reason": "scoring channel requires revealed replay"}
            )
            applied.pop("channel", None)

    action["action"] = applied
    action["status"] = "ok" if applied else "noop"
    return action


def execute_tool(name: str, arguments: Dict[str, Any], ctx: ToolContext) -> Dict[str, Any]:
    args = arguments or {}
    RETRO = {
        "compare_policies",
        "get_random_distribution",
        "evaluate_budget",
        "analyze_geometry",
        "get_registration_sensitivity",
        "generate_scientific_report",
        "reveal_recorded_measurement",
        "inspect_roi",  # can expose post-selection AFM scoring rows
    }
    if ctx.planning_mode and name in RETRO:
        result = {
            "tool": name,
            "status": "WITHHELD",
            "reason": (
                "Prospective planning mode: evaluation metrics and scoring-only references "
                "cannot influence measurement recommendations"
            ),
            "planning_mode": True,
        }
        ctx.tool_trace.append({"name": name, "input": args, "result_summary": _summarize_tool(result)})
        return result
    field = args.get("field") or ctx.field or "brass_eval"
    policy = args.get("policy") or ctx.policy
    region_id = args.get("region_id") or ctx.region_id
    limit = max(1, min(50, int(args.get("limit") or 10)))
    if name in {"inspect_roi", "reveal_recorded_measurement"} and (field, policy, region_id) != (ctx.field, ctx.policy, ctx.region_id):
        return {"status": "WITHHELD", "reason": "Reference grant is restricted to the verified field, policy and region"}

    if name == "list_datasets":
        result = _tool_list_datasets(ctx)
    elif name == "inspect_channel":
        result = _tool_inspect_channel(ctx, field, str(args.get("channel") or "se"))
    elif name == "inspect_roi":
        # AFM scoring fields require server-owned reveal — never client body alone
        if ctx.replay_state != "revealed" or not ctx.target_lock_verified:
            result = {
                "tool": "inspect_roi",
                "status": "WITHHELD",
                "reason": (
                    "AFM scoring / post-selection metrics withheld until server-owned "
                    "lock+reveal (prospective survey evidence only)"
                ),
                "field": field,
                "region_id": region_id,
                "replay_state": ctx.replay_state,
                "target_lock_verified": bool(ctx.target_lock_verified),
                "survey_only": True,
            }
        else:
            result = det.tool_inspect_region(ctx.tables, field, policy, region_id)
            result = {**result, "tool": "inspect_roi"}
    elif name == "find_candidate_regions":
        result = _tool_find_candidates(ctx, field, policy, limit)
    elif name == "compare_policies":
        result = det.tool_compare_policies(ctx.tables, field)
    elif name == "analyze_geometry":
        result = det.tool_get_geometry_results(ctx.tables, field)
        result = {**result, "tool": "analyze_geometry"}
    elif name == "analyze_elemental_evidence":
        result = _tool_elemental(field)
    elif name == "check_registration":
        result = _tool_check_registration(ctx, field)
    elif name == "recommend_measurement":
        result = _tool_recommend(ctx, field, policy, limit)
    elif name == "evaluate_budget":
        result = det.tool_get_budget_curve(ctx.tables, field)
        result = {**result, "tool": "evaluate_budget"}
    elif name == "get_random_distribution":
        result = det.tool_get_random_distribution(ctx.tables, field)
    elif name == "get_registration_sensitivity":
        result = det.tool_get_registration_sensitivity(ctx.tables, field)
    elif name == "get_provenance":
        result = det.tool_get_provenance(ctx.run)
    elif name == "reveal_recorded_measurement":
        result = _tool_reveal(ctx, field, region_id)
        if result.get("ui_hint"):
            ui = _validate_ui_action(result["ui_hint"])
            if ui.get("action"):
                ctx.ui_actions.append(ui["action"])
    elif name == "generate_scientific_report":
        result = _tool_report(ctx, field, args.get("focus"))
    elif name in {
        "start_investigation",
        "inspect_available_evidence",
        "propose_next_measurement",
        "inspect_prediction",
        "inspect_uncertainty",
        "lock_measurement",
        "reveal_recorded_observation",
        "update_scientific_model",
        "summarize_investigation",
    }:
        from studio.api import adaptive_session as adap
        sid = getattr(ctx, "adaptive_session_id", None)
        if args.get("session_id") and args["session_id"] != sid and name != "start_investigation":
            return {"status": "WITHHELD", "reason": "Adaptive session must belong to this investigation context"}
        if name == "start_investigation":
            created = adap.create_session(
                field_id=str(args.get("field_id") or ctx.field or "synthetic_demo"),
                budget_k=int(args.get("budget_k") or 5),
                seed=int(args.get("seed") or 101),
            )
            ctx.adaptive_session_id = created["session_id"]
            result = created
        else:
            if not sid:
                result = {"tool": name, "status": "error", "reason": "no adaptive session_id — call start_investigation"}
            else:
                result = adap.dispatch(str(sid), name, args)
                result = {**result, "session_id": sid}
    elif name == "ui_workspace_action":
        result = _validate_ui_action(args)
        if result.get("action"):
            ctx.ui_actions.append(result["action"])
    elif name == "scientific_limitations":
        result = det.tool_scientific_limitations(ctx.run)
    else:
        result = {"tool": name, "status": "unknown_tool", "error": f"Unsupported tool: {name}"}

    ctx.tool_trace.append({"name": name, "input": args, "result_summary": _summarize_tool(result)})
    return result


def _summarize_tool(result: Dict[str, Any]) -> Dict[str, Any]:
    keys = ("tool", "field", "status", "note", "registration", "eds_quantitative_proxy")
    return {k: result[k] for k in keys if k in result}


def _survey_channels(specimen):
    return ["se", "gmag", "qsum"] if specimen["has_bsd"] else ["se"]


def _workspace_context_message(ctx: ToolContext) -> str:
    from studio.api.naming import experiment_label, field_label, policy_label

    from studio.api.synthetic_demo import is_synthetic_field, resolve_specimen

    if is_synthetic_field(ctx.field or ""):
        specimen = resolve_specimen(ctx.field)
        experiment = (
            f"- experiment: {experiment_label('synthetic_demo')} (synthetic_world_v2)\n"
            f"- survey channels: {', '.join(_survey_channels(specimen))}. "
            "SE is secondary electron, gmag and qsum are BSD magnitude and sum. "
            "AFM is a held-out topographic reference, never a survey input.\n"
            f"- comparison artifacts only: {ctx.run.run_id}. Do not attribute their results to this specimen.\n"
        )
    else:
        experiment = (f"- experiment: {experiment_label(ctx.run.run_id)} (run_id={ctx.run.run_id})\n"
                      f"- scientific_status: {ctx.run.scientific_status}\n")
    return (
        f"Active Studio workspace context (authoritative for defaults):\n{experiment}"
        f"- specimen: {field_label(ctx.field or '')} (field={ctx.field})\n"
        f"- selection_method: {policy_label(ctx.policy or '')} (policy={ctx.policy})\n"
        f"- region_id: {ctx.region_id}\n"
        f"- replay_state: {ctx.replay_state}\n"
        f"- target_lock_verified: {bool(ctx.target_lock_verified)}\n"
        f"- planning_mode: {bool(ctx.planning_mode)}\n"
        "Investigate with tools before answering. Prefer the active specimen unless the user names another.\n"
        "Do not upload or request image bytes. Never claim unlock authority for held-out references."
    )


def _client():
    from anthropic import Anthropic

    # Disable SDK automatic retries — each billable attempt must be reserved separately
    return Anthropic(max_retries=0)


@dataclass
class UsageAccumulator:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_creation_input_tokens: int = 0
    cache_read_input_tokens: int = 0
    model: str = ""

    def add(self, usage: Any, model: str) -> None:
        self.model = model
        if usage is None:
            return
        self.input_tokens += int(getattr(usage, "input_tokens", 0) or 0)
        self.output_tokens += int(getattr(usage, "output_tokens", 0) or 0)
        self.cache_creation_input_tokens += int(getattr(usage, "cache_creation_input_tokens", 0) or 0)
        self.cache_read_input_tokens += int(getattr(usage, "cache_read_input_tokens", 0) or 0)

    def billable_input_tokens(self) -> int:
        # Conservative: count cache write/read categories toward estimated cost
        return self.input_tokens + self.cache_creation_input_tokens + self.cache_read_input_tokens

    def as_dict(self) -> Dict[str, Any]:
        cost = estimate_cost_usd(self.model or primary_model(), self.billable_input_tokens(), self.output_tokens)
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_creation_input_tokens": self.cache_creation_input_tokens,
            "cache_read_input_tokens": self.cache_read_input_tokens,
            "billable_input_tokens": self.billable_input_tokens(),
            "total_tokens": self.billable_input_tokens() + self.output_tokens,
            "estimated_cost_usd": round(cost, 6),
            "model": self.model or primary_model(),
            "note": "Estimated from public rates including cache token categories — not an exact invoice",
        }

    def cost(self) -> float:
        return estimate_cost_usd(self.model or primary_model(), self.billable_input_tokens(), self.output_tokens)


def _check_spend(session: det.AgentSession, usage: UsageAccumulator) -> Optional[str]:
    req_lim = request_spend_limit_usd()
    ses_lim = session_spend_limit_usd()
    if req_lim and usage.cost() > req_lim:
        return f"Request spend limit exceeded (${usage.cost():.4f} > ${req_lim:.2f})"
    projected = session.estimated_cost_usd + usage.cost()
    if ses_lim and projected > ses_lim:
        return f"Session spend limit exceeded (${projected:.4f} > ${ses_lim:.2f})"
    return None


def _spend_error_for_client(exc: BaseException) -> Tuple[str, str]:
    """Map internal spend/auth failures to specific sanitized client codes/messages."""
    raw = str(exc)
    key = raw.split(":")[-1] if ":" in raw else raw
    key = key.strip().split("(")[0].strip()
    mapping = {
        "request_reserve_exceeds_cap": (
            "budget_reserve_exceeds_request_cap",
            "This model round’s conservative cost estimate exceeds the per-request spend cap. "
            "Lower AI_MAX_OUTPUT_TOKENS or raise AI_REQUEST_SPEND_LIMIT_USD.",
        ),
        "request_budget_exhausted": (
            "request_budget_exhausted",
            "Cumulative request spend (including prior tool rounds) has reached the per-request cap.",
        ),
        "session_spend_cap": ("session_budget_exhausted", "Session spend limit reached."),
        "identity_spend_cap": ("identity_budget_exhausted", "Identity spend limit reached."),
        "global_spend_cap": ("global_budget_exhausted", "Global spend limit reached."),
        "spend_disabled": ("spend_disabled", "Spending is disabled by configuration (zero cap)."),
        "invalid_spend_cap_config": ("invalid_spend_config", "Spend cap configuration is invalid."),
        "postgres_required_for_public_claude": (
            "postgres_required",
            "Public Claude requires a ready PostgreSQL spend ledger.",
        ),
        "spend_ledger_unavailable": ("ledger_unavailable", "Spend ledger unavailable."),
        "postgres_ledger_unavailable": ("ledger_unavailable", "PostgreSQL spend ledger unavailable."),
        "schema_incompatible": (
            "ledger_schema_incompatible",
            "Spend ledger schema is missing required columns. Apply migrations and retry.",
        ),
        "duplicate_active_request_id": (
            "duplicate_request",
            "An active request with this id already exists.",
        ),
        "concurrent_request_limit": ("concurrent_limit", "Too many concurrent Claude requests."),
        "model_not_allowed_for_deployment": (
            "model_not_allowed",
            "Requested model is not enabled for this deployment.",
        ),
        "model_pricing_unverified": (
            "model_pricing_unverified",
            "Requested model lacks verified pricing for budget reservation.",
        ),
        "input_token_estimate_required": (
            "budget_estimate_failed",
            "Could not estimate input tokens for budget reservation.",
        ),
    }
    for needle, pair in mapping.items():
        if needle in raw or needle == key:
            return pair
    if "schema" in raw.lower():
        return mapping["schema_incompatible"]
    if "cancel" in raw.lower():
        return ("cancelled", "Investigation cancelled.")
    return ("provider_or_budget_error", "Claude request could not be completed (budget or provider).")


def _reserve_round(
    *,
    identity: str,
    session_key: str,
    request_id: str,
    model_id: str,
    estimated_input_tokens: int,
) -> Tuple[Any, int]:
    """Reserve conservative max cost before each billable provider call. Fail-closed.

    Returns (reservation, max_output_tokens_for_call). Shrinks output tokens when needed so
    the round fits the remaining cumulative request budget (multi-round tool use).
    """
    from studio.api import spend_ledger

    if model_id not in public_model_allowlist():
        raise RuntimeError("model_not_allowed_for_deployment")
    if not spend_ledger.postgres_ready_for_claude() and not (
        spend_ledger.allow_sqlite() and spend_ledger.ledger_available()
    ):
        if spend_ledger.require_postgres_for_public_claude():
            raise RuntimeError("postgres_required_for_public_claude")
        if not spend_ledger.ledger_available():
            raise RuntimeError("spend_ledger_unavailable")
    if estimated_input_tokens <= 0:
        raise RuntimeError("input_token_estimate_required")

    req_cap = spend_ledger.request_cap_usd()
    already = float(spend_ledger.request_spent(request_id)) + float(
        spend_ledger.outstanding(request_id=request_id)
    )
    remaining = req_cap - already
    if remaining <= 1e-9:
        raise RuntimeError("request_budget_exhausted")

    out_tokens = max_output_tokens()
    amount = spend_ledger.conservative_request_reserve_usd(
        model_id,
        out_tokens,
        estimated_input_tokens=estimated_input_tokens,
    )
    # Shrink output bound until the round fits remaining request budget
    while amount > remaining + 1e-12 and out_tokens > 256:
        out_tokens = max(256, out_tokens // 2)
        amount = spend_ledger.conservative_request_reserve_usd(
            model_id,
            out_tokens,
            estimated_input_tokens=estimated_input_tokens,
        )
    if amount > remaining + 1e-12:
        raise RuntimeError("request_reserve_exceeds_cap")
    if amount > req_cap + 1e-12:
        raise RuntimeError("request_reserve_exceeds_cap")

    res = spend_ledger.reserve(
        identity=identity or "anonymous",
        session_key=session_key or "default",
        request_id=request_id,
        max_usd=amount,
        model=model_id,
    )
    return res, out_tokens


def _build_messages(question: str, session: det.AgentSession, workspace_note: str) -> List[Dict[str, Any]]:
    messages: List[Dict[str, Any]] = []
    for turn in list(session.history)[-13:-1]:
        if turn.role in ("user", "assistant") and turn.content:
            messages.append({"role": turn.role, "content": turn.content})
    messages.append({"role": "user", "content": f"{workspace_note}\n\nUser question:\n{question}"})
    return messages


def _finalize_reply(
    *,
    text: str,
    ctx: ToolContext,
    usage: UsageAccumulator,
    engine: str,
    session: det.AgentSession,
    thinking: Optional[List[str]] = None,
    model_id: str,
    cancelled: bool = False,
) -> Dict[str, Any]:
    citations = [
        str(ctx.run.evaluation_dir.relative_to(PROJECT_ROOT)),
        f"run_id={ctx.run.run_id}",
    ]
    for tr in ctx.tool_trace:
        citations.append(f"tool:{tr['name']}")
    reply = {
        "answer": text
        or (
            "Investigation cancelled."
            if cancelled
            else "Investigated registered artifacts but produced no text. See tool results."
        ),
        "calculated_evidence": {"tool_trace": ctx.tool_trace, "ui_actions": ctx.ui_actions},
        "scientific_explanation": text,
        "recommended_follow_up": "Ask about another field, random p95, a region_id, or registration limits.",
        "reliability_status": "TOOL_GROUNDED",
        "citations": citations,
        "limitations": list(ctx.run.known_limitations[:6]) if ctx.run else [],
        "hypothesis_flags": [],
        "verified_observations": [
            "Numeric comparisons from registered experiment artifacts only",
            "No evaluation-time retuning",
            "No imagery uploaded to Anthropic",
        ],
        "reliability_note": "TOOL_GROUNDED",
        "tool": ctx.tool_trace[-1]["name"] if ctx.tool_trace else "claude_agent",
        "tools_used": [t["name"] for t in ctx.tool_trace],
        "ui_actions": ctx.ui_actions,
        "claude_enabled": True,
        "engine": engine,
        "model": model_id,
        "field": ctx.field,
        "policy": ctx.policy,
        "region_id": ctx.region_id,
        "run_id": ctx.run.run_id,
        "workspace_field": ctx.field,
        "replay_state": ctx.replay_state,
        "token_usage": usage.as_dict(),
        "thinking_present": bool(thinking),
        "cancelled": cancelled,
    }
    session.last_tool = reply["tool"]
    session.last_field = ctx.field
    session.history.append(det.ChatTurn("assistant", reply["answer"], tool=reply["tool"]))
    session.token_input += usage.input_tokens
    session.token_output += usage.output_tokens
    session.estimated_cost_usd += usage.as_dict()["estimated_cost_usd"]
    reply["history_len"] = len(session.history)
    reply["session_token_usage"] = {
        "input_tokens": session.token_input,
        "output_tokens": session.token_output,
        "estimated_cost_usd": round(session.estimated_cost_usd, 6),
        "session_spend_limit_usd": session_spend_limit_usd(),
    }
    return reply


def _prepare_ctx(
    *,
    question: str,
    field: Optional[str],
    policy: Optional[str],
    region_id: Optional[str],
    run_id: Optional[str],
    session_id: str,
    replay_state: str,
    target_lock_verified: bool = False,
    planning_mode: bool = False,
) -> Tuple[det.AgentSession, ToolContext, List[Dict[str, Any]]]:
    session = det.get_session(session_id)
    session.history.append(det.ChatTurn("user", question))
    run, tables = det._load_run_tables(run_id)
    ctx = ToolContext(
        run_id=run_id,
        field=field or "synthetic_demo",
        policy=policy,
        region_id=region_id,
        replay_state=replay_state if replay_state in VALID_REPLAY else "survey",
        target_lock_verified=bool(target_lock_verified),
        planning_mode=bool(planning_mode),
        tables=tables,
        run=run,
    )
    messages = _build_messages(question, session, _workspace_context_message(ctx))
    return session, ctx, messages


def claude_answer(
    question: str,
    *,
    field: Optional[str] = None,
    policy: Optional[str] = None,
    region_id: Optional[str] = None,
    run_id: Optional[str] = None,
    session_id: str = "default",
    model: Optional[str] = None,
    review: bool = False,
    light: bool = False,
    replay_state: str = "survey",
    target_lock_verified: bool = False,
    planning_mode: bool = False,
    request_id: Optional[str] = None,
    identity: str = "anonymous",
) -> Dict[str, Any]:
    from studio.api import spend_ledger

    load_project_dotenv()
    if not claude_configured():
        raise RuntimeError("Claude not configured")
    if not spend_ledger.ledger_available():
        raise RuntimeError("spend_ledger_unavailable")

    studio_id = session_id.partition(":")[0]
    rid = register_request(request_id, identity=identity, session_id=studio_id)
    session, ctx, messages = _prepare_ctx(
        question=question,
        field=field,
        policy=policy,
        region_id=region_id,
        run_id=run_id,
        session_id=session_id,
        replay_state=replay_state,
        target_lock_verified=target_lock_verified,
        planning_mode=planning_mode,
    )
    if session.estimated_cost_usd >= session_spend_limit_usd() > 0:
        clear_request(rid)
        raise RuntimeError("Session spend limit already reached")

    model_id = resolve_model(model, review=review, light=light)
    if model_id not in APPROVED_MODELS:
        clear_request(rid)
        raise RuntimeError("model_not_allowlisted")
    usage = UsageAccumulator()
    client = _client()
    thinking_all: List[str] = []
    cancelled = False
    last_reservation = None

    try:
        for _round in range(max_tool_rounds()):
            if is_cancelled(rid):
                cancelled = True
                break
            spend_err = _check_spend(session, usage)
            if spend_err and usage.input_tokens > 0:
                break

            # Atomic reservation BEFORE the billable provider call — count actual context
            est_in = estimate_message_tokens(
                system_prompt=SYSTEM_PROMPT, tools=TOOL_DEFINITIONS, messages=messages
            )
            try:
                last_reservation, call_max_out = _reserve_round(
                    identity=identity,
                    session_key=studio_id,
                    request_id=rid,
                    model_id=model_id,
                    estimated_input_tokens=est_in,
                )
            except RuntimeError as exc:
                if usage.input_tokens > 0:
                    break
                clear_request(rid)
                code, msg = _spend_error_for_client(exc)
                raise RuntimeError(f"{code}:{msg}") from exc

            try:
                resp = client.messages.create(
                    model=model_id,
                    max_tokens=call_max_out,
                    system=SYSTEM_PROMPT,
                    tools=TOOL_DEFINITIONS,
                    messages=messages,
                )
            except Exception:
                # Provider call may have been billed — charge reserved amount conservatively
                spend_ledger.charge_unknown_usage(last_reservation, reason="provider_error_unknown_usage", model=model_id)
                last_reservation = None
                raise

            round_usage = UsageAccumulator()
            round_usage.add(resp.usage, model_id)
            usage.add(resp.usage, model_id)
            spend_ledger.reconcile(
                last_reservation,
                actual_usd=round_usage.cost(),
                input_tokens=round_usage.billable_input_tokens(),
                output_tokens=round_usage.output_tokens,
                model=model_id,
                status="settled",
            )
            last_reservation = None
            try:
                from studio.api.studio_sessions import record_spend_global

                record_spend_global(round_usage.cost(), session_key=studio_id)
            except Exception:
                pass
            thinking_all.extend(extract_thinking_from_content(resp.content))

            if _check_spend(session, usage):
                text = extract_text_from_content(resp.content) or (
                    "Stopped: configurable API spend limit reached for this session/request."
                )
                return _finalize_reply(
                    text=text,
                    ctx=ctx,
                    usage=usage,
                    engine="claude_tool_agent_v1_spend_limit",
                    session=session,
                    thinking=thinking_all,
                    model_id=model_id,
                )

            if resp.stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": content_to_api_dicts(resp.content)})
                tool_results = []
                for block in resp.content:
                    if _block_type(block) != "tool_use":
                        continue
                    if is_cancelled(rid):
                        cancelled = True
                        break
                    name = block.name if not isinstance(block, dict) else block["name"]
                    tool_id = block.id if not isinstance(block, dict) else block["id"]
                    inp = (block.input if not isinstance(block, dict) else block.get("input")) or {}
                    result = execute_tool(name, dict(inp), ctx)
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": json.dumps(result, default=str)[:12000],
                        }
                    )
                if cancelled:
                    break
                messages.append({"role": "user", "content": tool_results})
                continue

            text = extract_text_from_content(resp.content)
            return _finalize_reply(
                text=text,
                ctx=ctx,
                usage=usage,
                engine="claude_tool_agent_v1",
                session=session,
                thinking=thinking_all,
                model_id=model_id,
            )

        text = (
            "Investigation cancelled by user."
            if cancelled
            else (
                "Reached the tool-round or spend bound while investigating. "
                f"Tools used: {[t['name'] for t in ctx.tool_trace]}."
            )
        )
        return _finalize_reply(
            text=text,
            ctx=ctx,
            usage=usage,
            engine="claude_tool_agent_v1_bounded",
            session=session,
            thinking=thinking_all,
            model_id=model_id,
            cancelled=cancelled,
        )
    finally:
        if last_reservation is not None:
            try:
                # Interrupted after reserve — unknown whether provider billed
                spend_ledger.charge_unknown_usage(
                    last_reservation, reason="interrupted_unknown_usage", model=model_id
                )
            except Exception:
                pass
        clear_request(rid)


def claude_stream(
    question: str,
    *,
    field: Optional[str] = None,
    policy: Optional[str] = None,
    region_id: Optional[str] = None,
    run_id: Optional[str] = None,
    session_id: str = "default",
    model: Optional[str] = None,
    review: bool = False,
    light: bool = False,
    replay_state: str = "survey",
    target_lock_verified: bool = False,
    planning_mode: bool = False,
    request_id: Optional[str] = None,
    identity: str = "anonymous",
) -> Generator[Dict[str, Any], None, None]:
    from studio.api import spend_ledger

    load_project_dotenv()
    t0 = time.time()
    studio_id = session_id.partition(":")[0]
    rid = register_request(request_id, identity=identity, session_id=studio_id)
    yield {"event": "status", "data": {"phase": "start", "request_id": rid, "claude_configured": claude_configured()}}

    if not claude_configured():
        yield {"event": "fallback", "data": {"reason": "claude_not_configured"}}
        reply = _offline_context_answer(
            question, field=field, policy=policy, region_id=region_id, run_id=run_id, session_id=session_id, planning_mode=planning_mode
        )
        yield {"event": "final", "data": reply}
        clear_request(rid)
        return

    if not spend_ledger.ledger_available():
        yield {"event": "error", "data": {"code": "ledger_unavailable", "message": "Spend ledger unavailable."}}
        clear_request(rid)
        return

    try:
        session, ctx, messages = _prepare_ctx(
            question=question,
            field=field,
            policy=policy,
            region_id=region_id,
            run_id=run_id,
            session_id=session_id,
            replay_state=replay_state,
            target_lock_verified=target_lock_verified,
            planning_mode=planning_mode,
        )
    except Exception as exc:  # noqa: BLE001
        yield {"event": "error", "data": {"message": "Workspace unavailable. Check the selected experiment."}}
        clear_request(rid)
        return

    if session.estimated_cost_usd >= session_spend_limit_usd() > 0:
        yield {"event": "error", "data": {"message": "Session spend limit already reached", "code": "usage_limit"}}
        if session.history and session.history[-1].role == "user":
            session.history.pop()
        clear_request(rid)
        return

    model_id = resolve_model(model, review=review, light=light)
    if model_id not in APPROVED_MODELS:
        yield {"event": "error", "data": {"message": "Model not on public allowlist"}}
        clear_request(rid)
        return
    usage = UsageAccumulator()
    thinking_all: List[str] = []
    final_text = ""
    cancelled = False
    last_reservation = None
    stream_terminal_error: Optional[Dict[str, str]] = None

    try:
        client = _client()
        for round_i in range(max_tool_rounds()):
            if is_cancelled(rid):
                cancelled = True
                break
            yield {
                "event": "status",
                "data": {"phase": "model", "round": round_i + 1, "model": model_id, "request_id": rid},
            }
            est_in = estimate_message_tokens(
                system_prompt=SYSTEM_PROMPT, tools=TOOL_DEFINITIONS, messages=messages
            )
            try:
                last_reservation, call_max_out = _reserve_round(
                    identity=identity,
                    session_key=studio_id,
                    request_id=rid,
                    model_id=model_id,
                    estimated_input_tokens=est_in,
                )
            except RuntimeError as exc:
                code, msg = _spend_error_for_client(exc)
                stream_terminal_error = {"message": msg, "code": code}
                yield {"event": "error", "data": stream_terminal_error}
                break

            try:
                with client.messages.stream(
                    model=model_id,
                    max_tokens=call_max_out,
                    system=SYSTEM_PROMPT,
                    tools=TOOL_DEFINITIONS,
                    messages=messages,
                ) as stream:
                    for event in stream:
                        if is_cancelled(rid):
                            cancelled = True
                            break
                        et = getattr(event, "type", None)
                        if et == "content_block_delta":
                            delta = getattr(event, "delta", None)
                            dtype = getattr(delta, "type", None) if delta else None
                            if dtype == "text_delta":
                                chunk = getattr(delta, "text", "") or ""
                                if chunk:
                                    yield {"event": "text_delta", "data": {"text": chunk}}
                            elif dtype == "thinking_delta":
                                pass
                        elif et == "content_block_start":
                            block = getattr(event, "content_block", None)
                            if block is not None and _block_type(block) == "tool_use":
                                yield {
                                    "event": "tool_start",
                                    "data": {
                                        "name": getattr(block, "name", None),
                                        "id": getattr(block, "id", None),
                                    },
                                }
                    if cancelled:
                        # Stream may already have incurred provider usage
                        spend_ledger.charge_unknown_usage(
                            last_reservation, reason="cancelled_unknown_usage", model=model_id
                        )
                        last_reservation = None
                        break
                    resp = stream.get_final_message()
            except Exception:
                if last_reservation is not None:
                    spend_ledger.charge_unknown_usage(
                        last_reservation, reason="provider_error_unknown_usage", model=model_id
                    )
                    last_reservation = None
                raise

            round_usage = UsageAccumulator()
            round_usage.add(resp.usage, model_id)
            usage.add(resp.usage, model_id)
            spend_ledger.reconcile(
                last_reservation,
                actual_usd=round_usage.cost(),
                input_tokens=round_usage.billable_input_tokens(),
                output_tokens=round_usage.output_tokens,
                model=model_id,
                status="settled",
            )
            last_reservation = None
            try:
                from studio.api.studio_sessions import record_spend_global

                record_spend_global(round_usage.cost(), session_key=studio_id)
            except Exception:
                pass
            thinking_all.extend(extract_thinking_from_content(resp.content))
            if _check_spend(session, usage):
                final_text = extract_text_from_content(resp.content) or (
                    "Stopped: configurable API spend limit reached."
                )
                break

            if resp.stop_reason == "tool_use":
                messages.append({"role": "assistant", "content": content_to_api_dicts(resp.content)})
                tool_results = []
                for block in resp.content:
                    if _block_type(block) != "tool_use":
                        continue
                    if is_cancelled(rid):
                        cancelled = True
                        break
                    name = block.name if not isinstance(block, dict) else block["name"]
                    tool_id = block.id if not isinstance(block, dict) else block["id"]
                    inp = (block.input if not isinstance(block, dict) else block.get("input")) or {}
                    yield {"event": "tool_executing", "data": {"name": name, "input": dict(inp)}}
                    result = execute_tool(name, dict(inp), ctx)
                    yield {
                        "event": "tool_result",
                        "data": {"name": name, "summary": _summarize_tool(result), "result": result},
                    }
                    if name == "ui_workspace_action" and ctx.ui_actions:
                        yield {"event": "ui_action", "data": ctx.ui_actions[-1]}
                    tool_results.append(
                        {
                            "type": "tool_result",
                            "tool_use_id": tool_id,
                            "content": json.dumps(result, default=str)[:12000],
                        }
                    )
                if cancelled:
                    break
                messages.append({"role": "user", "content": tool_results})
                continue

            final_text = extract_text_from_content(resp.content)
            break
        else:
            final_text = (
                f"Reached tool-round bound. Tools used: {[t['name'] for t in ctx.tool_trace]}."
            )

        if cancelled and not final_text:
            final_text = "Investigation cancelled by user."
            stream_terminal_error = stream_terminal_error or {
                "message": "Investigation cancelled by user.",
                "code": "cancelled",
            }

        # Preserve the specific reservation/budget error — never overwrite with a generic message
        if not final_text and usage.input_tokens == 0:
            if stream_terminal_error:
                return
            if cancelled:
                yield {"event": "error", "data": {"message": "Investigation cancelled.", "code": "cancelled"}}
                return
            yield {
                "event": "error",
                "data": {
                    "message": "No billable Claude response was produced.",
                    "code": "no_billable_response",
                },
            }
            return

        reply = _finalize_reply(
            text=final_text,
            ctx=ctx,
            usage=usage,
            engine="claude_tool_agent_v1_stream",
            session=session,
            thinking=thinking_all,
            model_id=model_id,
            cancelled=cancelled,
        )
        reply["elapsed_s"] = round(time.time() - t0, 3)
        reply["request_id"] = rid
        for action in ctx.ui_actions:
            yield {"event": "ui_action", "data": action}
        yield {"event": "usage", "data": reply["token_usage"]}
        yield {"event": "final", "data": reply}
    except Exception as exc:  # noqa: BLE001
        safe_msg = type(exc).__name__
        yield {"event": "fallback", "data": {"reason": "claude_error", "message": safe_msg}}
        if session.history and session.history[-1].role == "user":
            session.history.pop()
        reply = _offline_context_answer(
            question, field=field, policy=policy, region_id=region_id, run_id=run_id, session_id=session_id, planning_mode=planning_mode
        )
        reply["claude_fallback_reason"] = safe_msg
        yield {"event": "final", "data": reply}
    finally:
        if last_reservation is not None:
            try:
                spend_ledger.charge_unknown_usage(
                    last_reservation, reason="interrupted_unknown_usage", model=model_id
                )
            except Exception:
                pass
        clear_request(rid)


def _offline_context_answer(question: str, *, field, policy, region_id, run_id, session_id, planning_mode: bool):
    """Deterministic answers when Claude is unavailable. Prospective mode withholds scoring-only evidence."""
    q = (question or "").strip().lower()
    if planning_mode:
        run = get_run(run_id)
        # Allow survey-channel inventory questions without exposing held-out AFM / scores
        survey_ask = any(
            k in q
            for k in (
                "survey channel",
                "available channel",
                "which channel",
                "what channel",
                "channels available",
                "list channel",
                "se channel",
                "bsd",
                "secondary electron",
            )
        ) and not any(k in q for k in ("afm", "score", "coverage", "random p95", "reveal", "observation result"))
        if survey_ask:
            from studio.api.synthetic_demo import is_synthetic_field, resolve_specimen

            fid = field or "synthetic_demo"
            channels = ["se"]
            notes = ["Secondary Electron (SE) survey is available for navigation and planning."]
            if is_synthetic_field(fid):
                meta = resolve_specimen(fid)
                channels = _survey_channels(meta)
                if meta.get("has_bsd"):
                    notes.append("BSD magnitude / sum maps are available on this synthetic specimen.")
                else:
                    notes.append("BSD is unavailable on this specimen (SEM-only / missing_bsd).")
                notes.append(
                    "AFM is a held-out scoring reference — not shown during prospective survey/locked modes."
                )
                notes.append(f"Registration label: SYNTHETIC_KNOWN (seed {meta.get('seed')}).")
            else:
                channels.extend(["gmag", "qsum"] if fid != "wire_60um" else [])
                notes.append("Registration is LIMITED on real fields; AFM is scoring-only after lock+reveal.")
            from studio.api.naming import field_label
            if "topograph" in q or "height" in q:
                notes.append("Acquire a co-located AFM height map to test the apparent relief. "
                             "BSD magnitude alone is not a calibrated height measurement.")
            return {
                "answer": (
                    f"Prospective survey channels for {field_label(fid)}: {', '.join(channels)}. "
                    + " ".join(notes)
                    + " Retrospective metrics and held-out measurements remain withheld in planning mode."
                ),
                "run_id": run.run_id,
                "field": fid,
                "policy": policy,
                "calculated_evidence": [{"survey_channels": channels}],
                "citations": [],
                "tools_used": ["inspect_channel"],
                "engine": "deterministic_prospective_guard",
                "reliability_status": "SURVEY_ONLY",
                "claude_enabled": False,
                "planning_mode": True,
            }
        return {
            "answer": (
                "Prospective mode: reference scores and retrospective conclusions are withheld. "
                "You can ask which survey channels are available, inspect SE/BSD survey imagery, "
                "or review frozen targets in Measurement Planning. Switch explicitly to retrospective "
                "evaluation for scored results."
            ),
            "run_id": run.run_id,
            "calculated_evidence": [],
            "citations": [],
            "tools_used": [],
            "engine": "deterministic_prospective_guard",
            "reliability_status": "WITHHELD",
            "claude_enabled": False,
            "planning_mode": True,
        }
    return det.answer(question, field=field, policy=policy, region_id=region_id, run_id=run_id, session_id=session_id)


def answer_with_claude_or_fallback(
    question: str,
    *,
    field: Optional[str] = None,
    policy: Optional[str] = None,
    region_id: Optional[str] = None,
    run_id: Optional[str] = None,
    session_id: str = "default",
    force_offline: bool = False,
    review: bool = False,
    light: bool = False,
    model: Optional[str] = None,
    replay_state: str = "survey",
    target_lock_verified: bool = False,
    planning_mode: bool = False,
    request_id: Optional[str] = None,
    identity: str = "anonymous",
) -> Dict[str, Any]:
    load_project_dotenv()
    if force_offline or not claude_configured():
        reply = _offline_context_answer(
            question, field=field, policy=policy, region_id=region_id, run_id=run_id, session_id=session_id, planning_mode=planning_mode
        )
        reply["claude_enabled"] = False
        reply["engine"] = reply.get("engine") or "deterministic_offline_assistant"
        return reply
    try:
        return claude_answer(
            question,
            field=field,
            policy=policy,
            region_id=region_id,
            run_id=run_id,
            session_id=session_id,
            model=model,
            review=review,
            light=light,
            replay_state=replay_state,
            target_lock_verified=target_lock_verified,
            planning_mode=planning_mode,
            request_id=request_id,
            identity=identity,
        )
    except Exception as exc:  # noqa: BLE001
        reply = _offline_context_answer(
            question, field=field, policy=policy, region_id=region_id, run_id=run_id, session_id=session_id, planning_mode=planning_mode
        )
        reply["claude_enabled"] = False
        reply["claude_fallback_reason"] = type(exc).__name__
        code = str(exc)
        if "spend" in code or "cap" in code or "ledger" in code:
            reply["engine"] = "spend_limit_guard"
            reply["reliability_status"] = "USAGE_LIMIT"
        else:
            reply["engine"] = "deterministic_scientific_tools_v3_fallback"
        return reply
