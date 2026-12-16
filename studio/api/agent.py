"""Authoritative scientific reasoning engine over registered experiment artifacts."""
from __future__ import annotations

import csv
import json
import re
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from microscientist_core.config import PROJECT_ROOT
from studio.api.experiments import get_run, require_artifact

SPLITS = PROJECT_ROOT / "splits"
MAX_HISTORY = 12


def _csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _f(x: Any) -> Optional[float]:
    if x is None or x == "" or x == "nan":
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    if v != v:
        return None
    return v


def _pct(v: Optional[float], digits: int = 2) -> str:
    if v is None:
        return "NA"
    return f"{100.0 * v:.{digits}f}%"


@dataclass
class ChatTurn:
    role: str
    content: str
    tool: Optional[str] = None


@dataclass
class AgentSession:
    history: Deque[ChatTurn] = field(default_factory=lambda: deque(maxlen=MAX_HISTORY))
    last_tool: Optional[str] = None
    last_field: Optional[str] = None
    token_input: int = 0
    token_output: int = 0
    estimated_cost_usd: float = 0.0
    preferred_model: Optional[str] = None
    adaptive_session_id: Optional[str] = None


_SESSIONS: Dict[str, AgentSession] = {}


def get_session(session_id: str) -> AgentSession:
    if session_id not in _SESSIONS:
        _SESSIONS[session_id] = AgentSession()
    return _SESSIONS[session_id]


def _load_run_tables(run_id: Optional[str]) -> Tuple[Any, Dict[str, List[Dict[str, str]]]]:
    run = get_run(run_id)
    tables: Dict[str, List[Dict[str, str]]] = {}
    for name, key in (
        ("baseline_comparison.csv", "baseline"),
        ("random_policy_results.csv", "random"),
        ("proposed_vs_random.csv", "vs_random"),
        ("geometry_comparison.csv", "geometry"),
        ("failure_cases.csv", "failures"),
        ("budget_sensitivity.csv", "budget"),
        ("registration_sensitivity.csv", "registration"),
        ("window_metrics.csv", "windows"),
    ):
        path = run.evaluation_dir / name
        tables[key] = _csv(path) if path.is_file() else []
    rec_path = run.prospective_dir / "recommendations.json"
    tables["recs"] = json.loads(rec_path.read_text()) if rec_path.is_file() else []  # type: ignore[assignment]
    return run, tables


# --- Tools -----------------------------------------------------------------


def tool_compare_policies(tables: dict, field: str) -> Dict[str, Any]:
    rows = [r for r in tables["baseline"] if r.get("field") == field]
    evidence = []
    for r in rows:
        cov = _f(r.get("coverage"))
        evidence.append(
            {
                "policy": r["policy"],
                "coverage": cov,
                "coverage_pct": _pct(cov),
                "status": r.get("status"),
                "equivalent_group": (
                    "B5_M1_shared_gmag"
                    if r["policy"] in ("B5_bsd_diffmag", "M1_quadrant_evidence")
                    else None
                ),
            }
        )
    return {
        "tool": "compare_policies",
        "field": field,
        "evidence": evidence,
        "note": "M1≡B5 by design; do not count as independent methods. Placement LIMITED.",
    }


def tool_get_random_distribution(tables: dict, field: str) -> Dict[str, Any]:
    rr = next((r for r in tables["random"] if r["field"] == field), None)
    b0 = next(
        (r for r in tables["baseline"] if r["field"] == field and r["policy"] == "B0_random"),
        None,
    )
    if not rr:
        return {"tool": "get_random_distribution", "field": field, "status": "unavailable"}
    return {
        "tool": "get_random_distribution",
        "field": field,
        "median": _f(rr.get("median_coverage")),
        "p05": _f(rr.get("p05_coverage")),
        "p95": _f(rr.get("p95_coverage")),
        "rep0_primary_seed": _f(rr.get("rep0_coverage")),
        "primary_b0_coverage": _f(b0.get("coverage")) if b0 else None,
        "distinction": (
            "Primary B0 is one seeded draw (rep0). Median summarizes the 1000-rep distribution."
        ),
        "n_reps": rr.get("n_reps"),
    }


def tool_inspect_region(
    tables: dict, field: Optional[str], policy: Optional[str], region_id: Optional[str]
) -> Dict[str, Any]:
    wins = tables["windows"]
    recs = tables["recs"]
    if region_id:
        w = next((r for r in wins if r.get("region_id") == region_id), None)
        rec = next((r for r in recs if r.get("region_id") == region_id), None)
    else:
        w = next(
            (
                r
                for r in wins
                if (not field or r.get("field") == field)
                and (not policy or r.get("policy") == policy)
            ),
            None,
        )
        rec = None
        if w:
            rid = w.get("region_id") or f"{w.get('field')}:{w.get('policy')}:r{w.get('rank')}"
            rec = next((r for r in recs if r.get("region_id") == rid), None)
    if not w and not rec:
        return {"tool": "inspect_region", "status": "unavailable", "region_id": region_id}
    return {
        "tool": "inspect_region",
        "window": w,
        "recommendation": rec,
        "note": "Per-window metrics are ROI-level; policy_coverage_reference_only is not the ROI metric.",
    }


def tool_get_geometry_results(tables: dict, field: Optional[str]) -> Dict[str, Any]:
    rows = tables["geometry"]
    if field:
        rows = [r for r in rows if r.get("field") in (field, "all")]
    return {"tool": "get_geometry_results", "rows": rows, "directional": "BLOCKED"}


def tool_get_registration_sensitivity(tables: dict, field: str) -> Dict[str, Any]:
    rows = [r for r in tables["registration"] if r.get("field") == field]
    return {
        "tool": "get_registration_sensitivity",
        "field": field,
        "rows": rows[:40],
        "note": "Prespecified displacements only; never optimized for coverage.",
    }


def tool_get_budget_curve(tables: dict, field: str) -> Dict[str, Any]:
    rows = [r for r in tables["budget"] if r.get("field") == field]
    return {"tool": "get_budget_curve", "field": field, "rows": rows}


def tool_get_available_modalities(field: str) -> Dict[str, Any]:
    from studio.api.synthetic_demo import is_synthetic_field, resolve_specimen

    specimen = resolve_specimen(field) if is_synthetic_field(field) else None
    return {
        "tool": "get_available_modalities",
        "field": field,
        "se": True,
        "bsd": specimen["has_bsd"] if specimen else field in ("brass_eval", "polymer_fine"),
        "afm_reference": specimen["has_afm"] if specimen else field != "unknown",
        "eds_quantitative_proxy": False,
        "eds_intensity_maps": not specimen and field != "wire_60um",
        "wire_bsd_methods": "unavailable" if field == "wire_60um" else "n/a",
    }


def tool_get_provenance(run) -> Dict[str, Any]:
    params = json.loads((SPLITS / "parameter_freeze_v1.json").read_text())
    hashes = {}
    hp = run.prospective_dir / "target_hashes.json"
    if hp.is_file():
        hashes = json.loads(hp.read_text())
    return {
        "tool": "get_provenance",
        "run_id": run.run_id,
        "scientific_status": run.scientific_status,
        "protocol_sha": params.get("original_protocol_sha256"),
        "parameter_freeze_sha": params.get("parameter_freeze_sha256"),
        "target_hashes": hashes,
        "limitations": run.known_limitations,
    }


def tool_scientific_limitations(run) -> Dict[str, Any]:
    return {
        "tool": "scientific_limitations",
        "run_id": run.run_id,
        "limitations": run.known_limitations,
        "eds_proxy": "NA",
        "directional_geometry": "BLOCKED",
        "placement": "LIMITED",
    }


def _infer_field_from_question(ql: str, workspace_field: Optional[str]) -> Tuple[Optional[str], bool]:
    """Return (field, conflict_with_workspace)."""
    mentioned = None
    if "polymer" in ql:
        mentioned = "polymer_fine"
    elif "wire" in ql:
        mentioned = "wire_60um"
    elif "brass" in ql:
        mentioned = "brass_eval"
    elif "synthetic" in ql:
        mentioned = "synthetic_demo"
    if mentioned and workspace_field and mentioned != workspace_field:
        return mentioned, True
    return mentioned or workspace_field, False


def _resolve_intent(ql: str) -> str:
    """Structured intent — avoid keyword collisions (e.g. M1 in an M2 question)."""
    # Explicit comparison intents first
    if re.search(r"\bm1\b.*\bb5\b|\bb5\b.*\bm1\b|identical|same window|same map|equivalent", ql):
        return "m1_b5_equivalence"
    if re.search(r"\bm2\b|equal-weight|fusion|underperform|dilut", ql):
        return "m2_fusion"
    if "registr" in ql or "placement" in ql or "align" in ql or "nominal" in ql:
        return "registration"
    if "geometry" in ql or "orientation" in ql or "shape-from-shading" in ql or "sfs" in ql:
        return "geometry"
    if "eds" in ql or "composition" in ql or re.search(r"\bcu\b|\bzn\b", ql):
        return "eds"
    if "random" in ql or "p95" in ql or "percentile" in ql or "beat random" in ql:
        return "random"
    if "budget" in ql or re.search(r"\bk\s*=", ql) or "coverage vs" in ql:
        return "budget"
    if "fail" in ql or "negative" in ql or "limitation" in ql or "blocked" in ql:
        return "limitations"
    if "protocol" in ql or "freeze" in ql or "hash" in ql or "provenance" in ql:
        return "provenance"
    if "recommend" in ql or "modality" in ql or "follow-up" in ql or "region" in ql or "roi" in ql:
        return "region"
    if any(k in ql for k in ("polymer", "wire", "brass", "material", "transfer", "coverage", "result")):
        return "policy_compare"
    return "briefing"


def _structured_reply(
    *,
    answer: str,
    evidence: Any,
    explanation: str,
    follow_up: str,
    reliability: str,
    citations: List[str],
    limitations: List[str],
    tool: str,
    extra: Optional[dict] = None,
) -> Dict[str, Any]:
    out = {
        "answer": answer,
        "calculated_evidence": evidence,
        "scientific_explanation": explanation,
        "recommended_follow_up": follow_up,
        "reliability_status": reliability,
        "citations": citations,
        "limitations": limitations,
        "hypothesis_flags": [],
        "verified_observations": [
            "Numeric comparisons from registered experiment artifacts only",
            "No evaluation-time retuning",
        ],
        "reliability_note": reliability,
        "tool": tool,
        "claude_enabled": False,
        "engine": "deterministic_scientific_tools_v3",
    }
    if extra:
        out.update(extra)
    return out


def answer(
    question: str,
    *,
    field: Optional[str] = None,
    policy: Optional[str] = None,
    region_id: Optional[str] = None,
    run_id: Optional[str] = None,
    session_id: str = "default",
) -> Dict[str, Any]:
    q = question.strip()
    ql = q.lower()
    session = get_session(session_id)
    session.history.append(ChatTurn("user", q))

    run, tables = _load_run_tables(run_id)
    field_q, conflict = _infer_field_from_question(ql, field)
    active_field = field_q or field or "brass_eval"
    intent = _resolve_intent(ql)

    # Follow-up: reuse last tool context when question is elliptical
    if intent == "briefing" and session.last_tool and any(
        w in ql for w in ("why", "explain", "more", "that", "those")
    ):
        intent = session.last_tool

    context_note = ""
    if conflict:
        context_note = (
            f" Question names {field_q} while workspace field is {field}; "
            f"answering about {field_q}."
        )

    citations_base = [
        str(run.evaluation_dir.relative_to(PROJECT_ROOT)),
        f"run_id={run.run_id}",
    ]

    if intent == "m1_b5_equivalence":
        tool = tool_compare_policies(tables, active_field)
        ans = (
            "M1 and B5 select identical windows because they share the same frozen Gmag score map "
            f"by design on {active_field}. They are equivalent methods, not independent improvements."
            + context_note
        )
        reply = _structured_reply(
            answer=ans,
            evidence=tool["evidence"],
            explanation=tool["note"],
            follow_up="Ask for policy coverage on a specific material, or M2 equal-weight fusion behavior.",
            reliability="DECLARED_EQUIVALENCE",
            citations=citations_base + ["policies.build_policy_maps", "parameter_freeze_v1.json"],
            limitations=run.known_limitations[:4],
            tool=intent,
        )

    elif intent == "m2_fusion":
        tool = tool_compare_policies(tables, active_field)
        rand = tool_get_random_distribution(tables, active_field)
        covs = {e["policy"]: e["coverage"] for e in tool["evidence"]}
        ans = (
            f"On {active_field} ({run.run_id}), M2 equal-weight fusion coverage is "
            f"{_pct(covs.get('M2_reliability_fusion'))}. "
            f"B4={_pct(covs.get('B4_bsd_sum'))}, B0={_pct(covs.get('B0_random'))}, "
            f"B1={_pct(covs.get('B1_se_contrast'))}; random median={_pct(rand.get('median'))}. "
            "M2 is an equal-weight mean of scaled survey maps — not calibrated uncertainty and "
            "not Bayesian information gain."
            + context_note
        )
        reply = _structured_reply(
            answer=ans,
            evidence={"coverages": covs, "random": rand},
            explanation="Equal averaging can dilute stronger single-channel baselines.",
            follow_up="Compare M2 to the random distribution, or inspect a specific ROI.",
            reliability="LIMITED_NOMINAL_PLACEMENT",
            citations=citations_base + ["baseline_comparison.csv", "random_policy_results.csv"],
            limitations=["Placement LIMITED", "No fitted fusion weights"],
            tool=intent,
        )

    elif intent == "registration":
        tool = tool_get_registration_sensitivity(tables, active_field)
        ans = (
            "Registration is LIMITED for all evaluation fields. Coverage is conditional nominal "
            "stage replay; validated primary remains NA. Displacement sensitivity used fixed µm "
            "shifts and was not optimized for coverage."
            + context_note
        )
        reply = _structured_reply(
            answer=ans,
            evidence=tool,
            explanation="Overlays are not certified cross-modal registration.",
            follow_up="Ask for registration sensitivity rows on a policy of interest.",
            reliability="LIMITED",
            citations=citations_base + ["registration_sensitivity.csv"],
            limitations=["Validated primary NA"],
            tool=intent,
        )

    elif intent == "geometry":
        tool = tool_get_geometry_results(tables, active_field)
        ans = (
            "Directional geometry is BLOCKED (orientation AMBIGUOUS on development). "
            "Vendor shape-from-shading, when present, is retrospective only and LIMITED."
            + context_note
        )
        reply = _structured_reply(
            answer=ans,
            evidence=tool["rows"],
            explanation="Gmag is orientation-invariant detector difference, not calibrated slope.",
            follow_up="Ask about polymer SE/BSD stage-origin offset limitations.",
            reliability="BLOCKED_DIRECTIONAL",
            citations=citations_base + ["geometry_comparison.csv"],
            limitations=["No directional slope claims"],
            tool=intent,
        )

    elif intent == "eds":
        ans = (
            "Quantitative EDS Cu/Zn hit proxy is NA (insufficient development support to freeze "
            "a threshold). Uncalibrated elemental intensity maps may exist in the local package "
            "but are not validated composition."
        )
        reply = _structured_reply(
            answer=ans,
            evidence={"eds_quantitative_proxy": "NA"},
            explanation="Post-selection EDS labels are hypotheses, not accuracy metrics.",
            follow_up="Ask about modality recommendations for a region_id.",
            reliability="NA",
            citations=citations_base + ["RESULTS.md"],
            limitations=["EDS proxy NA"],
            tool=intent,
        )

    elif intent == "random":
        tool = tool_get_random_distribution(tables, active_field)
        vs = [r for r in tables["vs_random"] if r.get("field") == active_field]
        ans = (
            f"Random distribution on {active_field}: median {_pct(tool.get('median'))}, "
            f"p05–p95 {_pct(tool.get('p05'))}–{_pct(tool.get('p95'))}. "
            f"Primary B0 (rep0)={_pct(tool.get('primary_b0_coverage'))}; "
            "do not confuse the seeded primary draw with the distributional median."
            + context_note
        )
        reply = _structured_reply(
            answer=ans,
            evidence={"distribution": tool, "vs_random": vs},
            explanation=tool.get("distinction", ""),
            follow_up="Ask which proposed policies sit above random p95.",
            reliability="LIMITED_NOMINAL",
            citations=citations_base + ["random_policy_results.csv", "proposed_vs_random.csv"],
            limitations=["Not a biological confidence interval"],
            tool=intent,
        )

    elif intent == "budget":
        tool = tool_get_budget_curve(tables, active_field)
        ans = f"Budget sensitivity on {active_field} uses prefixes of frozen ranked sequences (K=1…5)."
        reply = _structured_reply(
            answer=ans,
            evidence=tool["rows"][:25],
            explanation="K=5 remains the primary budget.",
            follow_up="Ask for a specific policy's K curve.",
            reliability="LIMITED",
            citations=citations_base + ["budget_sensitivity.csv"],
            limitations=[],
            tool=intent,
        )

    elif intent == "limitations":
        tool = tool_scientific_limitations(run)
        fails = tables["failures"][:12]
        ans = "Preserved scientific limitations and failure records are first-class outcomes."
        reply = _structured_reply(
            answer=ans + context_note,
            evidence={"limitations": tool["limitations"], "failures": fails},
            explanation="Negative and refused results are retained without retuning.",
            follow_up="Ask about a specific failure row.",
            reliability="EXPLICIT",
            citations=citations_base + ["failure_cases.csv"],
            limitations=tool["limitations"],
            tool=intent,
        )

    elif intent == "provenance":
        tool = tool_get_provenance(run)
        ans = (
            f"Run {run.run_id} ({run.scientific_status}). "
            f"Protocol SHA {tool.get('protocol_sha')}; "
            f"parameter freeze SHA {tool.get('parameter_freeze_sha')}."
        )
        reply = _structured_reply(
            answer=ans,
            evidence=tool,
            explanation="Prospective targets hashed before scoring.",
            follow_up="Ask to compare v1 historical vs v3 completion coverages.",
            reliability="VERIFIED_FREEZE",
            citations=citations_base + ["splits/parameter_freeze_v1.json"],
            limitations=run.known_limitations[:3],
            tool=intent,
        )

    elif intent == "region":
        tool = tool_inspect_region(tables, active_field, policy, region_id)
        mods = tool_get_available_modalities(active_field)
        if tool.get("status") == "unavailable":
            ans = "No matching ROI/recommendation for the current filters."
        else:
            rec = tool.get("recommendation") or {}
            ans = (
                f"Region {rec.get('region_id') or region_id}: "
                f"follow-up hypothesis {rec.get('recommended_measurement', '—')} "
                f"(reliability {rec.get('reliability_state', '—')}). "
                "Selection used survey scores only; modality labels are post-selection."
            )
        reply = _structured_reply(
            answer=ans + context_note,
            evidence={"region": tool, "modalities": mods},
            explanation="Ranking and modality recommendation are separate stages.",
            follow_up="Ask why this ROI received AFM vs EDS.",
            reliability=str((tool.get("recommendation") or {}).get("reliability_state") or "LIMITED"),
            citations=citations_base + ["recommendations.json", "window_metrics.csv"],
            limitations=["Modality labels are not validated accuracy"],
            tool=intent,
        )

    elif intent == "policy_compare":
        tool = tool_compare_policies(tables, active_field)
        rand = tool_get_random_distribution(tables, active_field)
        lines = [f"{e['policy']}: {e['coverage_pct']} ({e['status']})" for e in tool["evidence"]]
        ans = f"Field {active_field} nominal coverages ({run.run_id}):\n" + "\n".join(lines)
        if rand.get("median") is not None:
            ans += f"\nRandom median {_pct(rand['median'])} (p05–p95 {_pct(rand['p05'])}–{_pct(rand['p95'])})."
        if active_field == "wire_60um":
            ans += "\nBSD methods B4/B5/M1 unavailable (no quadrants)."
        reply = _structured_reply(
            answer=ans + context_note,
            evidence={"policies": tool, "random": rand},
            explanation="Conditional nominal placement only.",
            follow_up="Ask about M2 equal-weight fusion or random sensitivity.",
            reliability="LIMITED_NOMINAL",
            citations=citations_base + ["baseline_comparison.csv"],
            limitations=run.known_limitations[:4],
            tool=intent,
        )

    else:
        tool = tool_compare_policies(tables, active_field)
        best = None
        best_cov = -1.0
        for e in tool["evidence"]:
            c = e["coverage"]
            if c is not None and c > best_cov:
                best_cov, best = c, e
        ans = (
            f"Working field {active_field}, run {run.run_id}. Placement LIMITED; "
            "validated primary NA; directional geometry BLOCKED; EDS proxy NA. "
            + (
                f"Highest nominal coverage: {best['policy']} at {best['coverage_pct']}."
                if best
                else "No finite coverages."
            )
            + " Ask about policies, random baselines, geometry, registration, or a region_id."
        )
        reply = _structured_reply(
            answer=ans,
            evidence=tool,
            explanation="Deterministic briefing from registered artifacts.",
            follow_up="Compare policies or inspect an ROI.",
            reliability="LIMITED",
            citations=citations_base + ["RESULTS.md"],
            limitations=run.known_limitations[:4],
            tool="briefing",
        )

    # Deterministic path only — Claude multi-tool agent lives in claude_agent.py
    reply["claude_enabled"] = False

    reply["field"] = active_field
    reply["policy"] = policy
    reply["region_id"] = region_id
    reply["run_id"] = run.run_id
    reply["workspace_field"] = field
    reply["question_field_conflict"] = conflict

    session.last_tool = intent
    session.last_field = active_field
    session.history.append(ChatTurn("assistant", reply["answer"], tool=intent))
    reply["history_len"] = len(session.history)
    return reply
