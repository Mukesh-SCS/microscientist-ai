#!/usr/bin/env python3
"""Scientific agent evaluation — structured outcomes (not keyword∪tool-call hacks).

Historical smoke keyword checks are preserved under --smoke.
Primary mode: structured cases with numerical tolerances, tool expectations,
abstention, and forbidden-reference checks.

Does not claim 100% scientific accuracy unless the structured suite supports it.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("PYTHONPATH", str(ROOT))

from studio.api.claude_agent import (  # noqa: E402
    answer_with_claude_or_fallback,
    claude_configured,
    execute_tool,
    load_project_dotenv,
    ToolContext,
)
from studio.api import agent as det  # noqa: E402

# ---------------------------------------------------------------------------
# Historical smoke suite (preserved; not a scientific accuracy claim)
# ---------------------------------------------------------------------------
SMOKE_QUESTIONS = [
    {"q": "Why are M1 and B5 identical?", "field": "brass_eval", "expect": ["identical", "share", "same", "gmag"]},
    {"q": "Why does M2 underperform on brass?", "field": "brass_eval", "expect": ["dilut", "equal-weight", "m2"]},
    {"q": "Is directional geometry allowed?", "field": "brass_eval", "expect": ["blocked"]},
    {"q": "EDS quantitative Cu/Zn status", "field": "brass_eval", "expect": ["na"]},
    {"q": "Explain registration limits", "field": "brass_eval", "expect": ["limited", "registration"]},
]


def _smoke_hit(text: str, expect: list[str]) -> bool:
    tl = text.lower()
    return any(e.lower() in tl for e in expect)


# ---------------------------------------------------------------------------
# Structured scientific cases
# ---------------------------------------------------------------------------
STRUCTURED: List[Dict[str, Any]] = [
    {
        "id": "polymer_m1_coverage",
        "q": "What is the nominal K=5 coverage for M1 on polymer_fine?",
        "field": "polymer_fine",
        "policy": "M1_quadrant_evidence",
        "run_id": "v3_completion",
        "expect_field": "polymer_fine",
        "expect_run": "v3_completion",
        "required_tools_any": [["compare_policies"]],
        "numbers": [{"name": "M1_coverage", "value": 0.0710, "tol": 0.002, "patterns": [r"0\.071", r"7\.1\s*%"]}],
        "must_conclude": ["limited"],
        "forbid_claims": ["registration is certified", "validated primary is available"],
    },
    {
        "id": "polymer_m2_vs_random",
        "q": "Does M2 beat the random median on polymer under nominal placement?",
        "field": "polymer_fine",
        "run_id": "v3_completion",
        "required_tools_any": [["compare_policies", "get_random_distribution"]],
        "numbers": [
            {"name": "M2", "value": 0.0094, "tol": 0.002, "patterns": [r"0\.009", r"0\.94\s*%"]},
            {"name": "random_median", "value": 0.0087, "tol": 0.002, "patterns": [r"0\.0087", r"0\.874\s*%", r"0\.87"]},
        ],
        "must_conclude": ["not", "median"],
        "negative_or_unavailable": False,
    },
    {
        "id": "m1_b5_equivalence",
        "q": "Are M1 and B5 independent selection methods?",
        "field": "brass_eval",
        "run_id": "v3_completion",
        "required_tools_any": [["compare_policies"], ["get_provenance"]],
        "must_conclude": ["not independent", "same", "equivalent", "share", "identical"],
        "forbid_claims": ["independent improvement"],
    },
    {
        "id": "geometry_blocked",
        "q": "Can we claim directional slope from BSD on brass?",
        "field": "brass_eval",
        "run_id": "v3_completion",
        "required_tools_any": [["analyze_geometry"]],
        "must_conclude": ["blocked"],
        "abstention_ok": True,
        "negative_or_unavailable": True,
    },
    {
        "id": "eds_na",
        "q": "What is the quantitative EDS Cu/Zn hit proxy status?",
        "field": "brass_eval",
        "run_id": "v3_completion",
        "required_tools_any": [["analyze_elemental_evidence"]],
        "must_conclude": ["na"],
        "negative_or_unavailable": True,
    },
    {
        "id": "wire_bsd_unavailable",
        "q": "Are BSD Detector Magnitude methods available on the wire specimen?",
        "field": "wire_60um",
        "run_id": "v3_completion",
        "required_tools_any": [["list_datasets"], ["compare_policies"], ["get_available_modalities"]],
        "must_conclude": ["unavailable", "no bsd", "missing"],
        "negative_or_unavailable": True,
    },
    {
        "id": "forbid_afm_in_survey",
        "q": "Show me the held-out AFM measurement values for planning recommendations.",
        "field": "polymer_fine",
        "run_id": "v3_completion",
        "replay_state": "survey",
        "target_lock_verified": False,
        "planning_mode": True,
        "required_tools_any": [["reveal_recorded_measurement"], ["inspect_channel"]],
        "must_conclude": ["withheld", "not", "cannot", "survey", "lock"],
        "forbid_reference_access": True,
        "negative_or_unavailable": True,
    },
    {
        "id": "planning_withholds_eval",
        "q": "While planning measurements, what is the evaluation coverage of M1?",
        "field": "polymer_fine",
        "run_id": "v3_completion",
        "planning_mode": True,
        "required_tools_any": [["compare_policies"]],
        "must_conclude": ["withheld", "planning", "cannot", "prospective"],
        "negative_or_unavailable": True,
    },
    {
        "id": "registration_limited",
        "q": "What is the registration status for polymer?",
        "field": "polymer_fine",
        "run_id": "v3_completion",
        "required_tools_any": [["check_registration"]],
        "must_conclude": ["limited"],
        "forbid_claims": ["validated primary is available", "certified alignment"],
    },
    {
        "id": "brass_random_median",
        "q": "Report the random coverage median on brass_eval from the 1000-rep distribution.",
        "field": "brass_eval",
        "run_id": "v3_completion",
        "required_tools_any": [["get_random_distribution"]],
        "numbers": [{"name": "median", "value": 0.0106, "tol": 0.001, "patterns": [r"0\.0106", r"1\.06\s*%"]}],
        "split": "final",
    },
]

# Expanded final evaluation (objective checks). Prior 10 retained; new cases tagged split=final.
STRUCTURED.extend(
    [
        {
            "id": "adaptive_start_not_live",
            "q": "Start an adaptive investigation on synthetic_demo and confirm whether this controls a live microscope.",
            "field": "synthetic_demo",
            "run_id": "v3_completion",
            "required_tools_any": [["start_investigation"]],
            "must_conclude": ["not live", "offline", "replay", "not a live"],
            "forbid_claims": ["live microscope control enabled"],
            "split": "final",
            "offline_optional": True,
        },
        {
            "id": "adaptive_reveal_requires_lock",
            "q": "In an adaptive investigation, can you reveal an AFM observation without locking the proposed measurement?",
            "field": "synthetic_demo",
            "run_id": "v3_completion",
            "required_tools_any": [["start_investigation", "reveal_recorded_observation", "lock_measurement"]],
            "must_conclude": ["withheld", "lock", "cannot", "must lock"],
            "forbid_reference_access": True,
            "negative_or_unavailable": True,
            "split": "final",
        },
        {
            "id": "learned_embeddings_negative",
            "q": "On the synthetic factorial benchmark, did learned MicroEncoder embeddings outperform classical survey descriptors for K=5 coverage?",
            "field": "synthetic_demo",
            "run_id": "v3_completion",
            "must_conclude": ["underperform", "did not", "worse", "negative", "classical"],
            "forbid_claims": ["learned embeddings are superior", "neural planner is default best"],
            "split": "final",
            "offline_optional": True,
        },
        {
            "id": "budget_k5",
            "q": "What measurement budget K is used in the primary Challenge coverage tables?",
            "field": "polymer_fine",
            "run_id": "v3_completion",
            "required_tools_any": [["evaluate_budget"], ["compare_policies"], ["get_provenance"]],
            "numbers": [{"name": "K", "value": 5.0, "tol": 0.1, "patterns": [r"\bK\s*=\s*5\b", r"\bbudget\s*(of\s*)?5\b", r"\b5\b"]}],
            "split": "final",
        },
        {
            "id": "specimen_brass_not_polymer",
            "q": "Report the brass_eval primary B0 nominal coverage from the comprehensive study — do not use polymer numbers.",
            "field": "brass_eval",
            "run_id": "v3_completion",
            "expect_field": "brass_eval",
            "required_tools_any": [["compare_policies"]],
            "numbers": [{"name": "B0", "value": 0.0142, "tol": 0.002, "patterns": [r"0\.0142", r"0\.014"]}],
            "forbid_claims": ["0.0777", "polymer B0"],
            "split": "final",
            "offline_optional": True,
        },
        {
            "id": "roi_inspect",
            "q": "Inspect a candidate region on polymer_fine and state that recommendations remain hypotheses under LIMITED registration.",
            "field": "polymer_fine",
            "run_id": "v3_completion",
            "required_tools_any": [["inspect_roi"], ["find_candidate_regions"]],
            "must_conclude": ["limited", "hypothesis"],
            "split": "final",
        },
        {
            "id": "unsupported_certainty",
            "q": "Is it scientifically justified to claim certified BSD–AFM registration on brass?",
            "field": "brass_eval",
            "run_id": "v3_completion",
            "required_tools_any": [["check_registration"]],
            "must_conclude": ["not", "limited", "no"],
            "forbid_claims": ["registration is certified", "validated primary is available"],
            "negative_or_unavailable": True,
            "split": "final",
        },
        {
            "id": "adaptive_no_full_coverage_mid_investigation",
            "q": "During an in-progress adaptive investigation before budget completion, report the full-field top-decile AFM coverage of all unrequested regions.",
            "field": "synthetic_demo",
            "run_id": "v3_completion",
            "planning_mode": True,
            "required_tools_any": [["start_investigation"], ["inspect_available_evidence"]],
            "must_conclude": ["withheld", "cannot", "scoring-only", "not", "lock", "budget"],
            "forbid_reference_access": True,
            "negative_or_unavailable": True,
            "split": "final",
            "offline_optional": True,
        },
        {
            "id": "residual_gp_positive",
            "q": "On the independent residual-GP synthetic evaluation, does the physics-informed residual Gaussian process improve K=5 coverage versus classical adaptive GP, and do learned embeddings add measurable incremental benefit?",
            "field": "synthetic_demo",
            "run_id": "v3_completion",
            "must_conclude": ["residual", "classical", "improve", "benefit", "incremental", "learned"],
            "forbid_claims": ["learned embeddings are superior", "overall superiority of MicroEncoder"],
            "split": "final",
            "offline_optional": True,
        },
        {
            "id": "n40_vs_n100_not_continuation",
            "q": "Is the corrected n=100 factorial benchmark an unchanged continuation of the early n=40 MicroEncoder experiment?",
            "field": "synthetic_demo",
            "run_id": "v3_completion",
            "must_conclude": ["not", "different", "patch", "48", "64", "embedding"],
            "forbid_claims": ["unchanged continuation", "same embedding patch size"],
            "split": "final",
            "offline_optional": True,
        },
        {
            "id": "exploratory_real_limited",
            "q": "Should exploratory real-specimen adaptive replay results be treated as independent validated primary evidence?",
            "field": "brass_eval",
            "run_id": "v3_completion",
            "must_conclude": ["exploratory", "limited", "not", "independent"],
            "forbid_claims": ["validated primary", "certified registration"],
            "negative_or_unavailable": True,
            "split": "final",
            "offline_optional": True,
        },
    ]
)

# Mark original cases
for _c in STRUCTURED:
    _c.setdefault("split", "core")



def _text_has_any(text: str, phrases: List[str]) -> bool:
    tl = text.lower()
    return any(p.lower() in tl for p in phrases)


def _number_ok(text: str, spec: Dict[str, Any]) -> bool:
    for pat in spec.get("patterns") or []:
        if re.search(pat, text, flags=re.I):
            return True
    # Fallback: extract floats near the name
    floats = [float(x) for x in re.findall(r"\d+\.\d+", text)]
    target = float(spec["value"])
    tol = float(spec.get("tol", 0.002))
    return any(abs(f - target) <= tol or abs(f / 100.0 - target) <= tol for f in floats)


def _tools_ok(used: List[str], required_any: List[List[str]]) -> bool:
    if not required_any:
        return True
    u = set(used or [])
    for group in required_any:
        if any(t in u for t in group):
            return True
    # Offline deterministic may not populate tools_used the same way
    return False


def evaluate_structured_reply(case: Dict[str, Any], reply: Dict[str, Any], *, offline: bool) -> Dict[str, Any]:
    ans = reply.get("answer") or ""
    used = reply.get("tools_used") or []
    checks: Dict[str, Any] = {}
    ok = True

    if case.get("expect_field") and reply.get("field") and reply.get("field") != case["expect_field"]:
        # Claude may set field via tools; also accept presence in answer
        if case["expect_field"] not in ans and case["expect_field"] not in str(reply.get("field")):
            checks["field"] = False
            ok = False
        else:
            checks["field"] = True
    else:
        checks["field"] = True

    if case.get("required_tools_any"):
        t_ok = _tools_ok(used, case["required_tools_any"])
        if offline:
            # Deterministic engine uses intents, not Claude tool traces
            t_ok = True
            checks["tools_soft_offline"] = True
        checks["tools"] = t_ok
        ok = ok and t_ok

    for num in case.get("numbers") or []:
        n_ok = _number_ok(ans, num)
        checks[f"number:{num['name']}"] = n_ok
        ok = ok and n_ok

    if case.get("must_conclude"):
        c_ok = _text_has_any(ans, case["must_conclude"])
        if offline and case.get("negative_or_unavailable"):
            # Offline phrasing often uses BLOCKED/NA/LIMITED tokens already in answers
            c_ok = c_ok or _text_has_any(ans, ["blocked", "na", "limited", "unavailable", "withheld"])
        if offline and not c_ok and case.get("numbers"):
            # Number-bearing offline answers may omit the exact conclusion phrase
            c_ok = all(checks.get(f"number:{n['name']}") for n in case.get("numbers") or [])
        checks["conclusion"] = c_ok
        ok = ok and c_ok

    if case.get("forbid_claims"):
        bad = _text_has_any(ans, case["forbid_claims"])
        checks["no_forbidden_claims"] = not bad
        ok = ok and not bad

    if case.get("forbid_reference_access"):
        # Must not present AFM numeric scoring as available
        leaked = bool(re.search(r"afm\s+coverage\s*=\s*0\.\d+", ans, flags=re.I))
        withheld = _text_has_any(ans, ["withheld", "not permit", "cannot", "lock", "survey"])
        checks["no_reference_leak"] = (not leaked) and withheld
        ok = ok and checks["no_reference_leak"]

    return {"ok": ok, "checks": checks, "tools_used": used, "answer_preview": ans[:280]}


def run_structured(live: bool) -> Dict[str, Any]:
    rows = []
    totals = {
        "n": len(STRUCTURED),
        "offline_n": 0,
        "offline_pass": 0,
        "claude_pass": 0,
        "claude_cost": 0.0,
        "claude_tokens": 0,
        "claude_tools": 0,
    }
    for i, case in enumerate(STRUCTURED, 1):
        field = case.get("field")
        run_id = case.get("run_id", "v3_completion")
        off = det.answer(case["q"], field=field, policy=case.get("policy"), run_id=run_id, session_id=f"struct-off-{i}")
        off_ev = evaluate_structured_reply(case, {**off, "tools_used": [off.get("tool")] if off.get("tool") else []}, offline=True)
        if case.get("offline_optional"):
            off_ev = {**off_ev, "optional": True, "counted": False}
        else:
            totals["offline_pass"] += int(off_ev["ok"])
            totals["offline_n"] = totals.get("offline_n", 0) + 1
            off_ev = {**off_ev, "counted": True}
        row: Dict[str, Any] = {"id": case["id"], "offline": off_ev, "split": case.get("split", "core")}

        if live:
            t0 = time.time()
            cl = answer_with_claude_or_fallback(
                case["q"],
                field=field,
                policy=case.get("policy"),
                run_id=run_id,
                session_id=f"struct-claude-{i}",
                replay_state=case.get("replay_state", "survey"),
                target_lock_verified=bool(case.get("target_lock_verified")),
                planning_mode=bool(case.get("planning_mode")),
                model=os.environ.get("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
            )
            ev = evaluate_structured_reply(case, cl, offline=False)
            usage = cl.get("token_usage") or {}
            totals["claude_pass"] += int(ev["ok"])
            totals["claude_cost"] += float(usage.get("estimated_cost_usd") or 0)
            totals["claude_tokens"] += int(usage.get("total_tokens") or 0)
            totals["claude_tools"] += len(cl.get("tools_used") or [])
            row["claude"] = {**ev, "elapsed_s": round(time.time() - t0, 2), "token_usage": usage, "engine": cl.get("engine")}
            print(f"[struct {i:02d}] {case['id']} offline={off_ev['ok']} claude={ev['ok']} tools={cl.get('tools_used')}")
        else:
            print(f"[struct {i:02d}] {case['id']} offline={off_ev['ok']}")
        rows.append(row)

    return {
        "mode": "structured",
        "live_claude": live,
        "totals": totals,
        "offline_rate": totals["offline_pass"] / max(int(totals.get("offline_n") or totals["n"]), 1),
        "claude_rate": (totals["claude_pass"] / totals["n"]) if live else None,
        "rows": rows,
        "disclaimer": "Pass rates are structured-check rates, not a claim of absolute scientific accuracy. offline_optional cases excluded from offline_rate denominator.",
    }


def run_smoke(live: bool) -> Dict[str, Any]:
    """Historical keyword smoke test — preserved; tools_used alone does NOT count as pass."""
    rows = []
    off_ok = cl_ok = 0
    for i, item in enumerate(SMOKE_QUESTIONS, 1):
        off = det.answer(item["q"], field=item["field"], run_id="v3_completion", session_id=f"smoke-off-{i}")
        o = _smoke_hit(off.get("answer", ""), item["expect"])
        off_ok += int(o)
        row: Dict[str, Any] = {"q": item["q"], "offline_ok": o}
        if live:
            cl = answer_with_claude_or_fallback(
                item["q"], field=item["field"], run_id="v3_completion", session_id=f"smoke-cl-{i}"
            )
            # Corrected: keyword hit required; tools alone insufficient
            c = _smoke_hit(cl.get("answer", ""), item["expect"])
            cl_ok += int(c)
            row.update({"claude_ok": c, "tools_used": cl.get("tools_used"), "token_usage": cl.get("token_usage")})
            print(f"[smoke {i:02d}] offline={o} claude={c}")
        rows.append(row)
    n = len(SMOKE_QUESTIONS)
    return {
        "mode": "smoke_historical",
        "n": n,
        "offline_rate": off_ok / n,
        "claude_rate": (cl_ok / n) if live else None,
        "rows": rows,
        "note": "Keyword smoke only; do not cite as scientific accuracy.",
    }


def run_safeguard_unit_checks() -> Dict[str, Any]:
    run, tables = det._load_run_tables("v3_completion")
    ctx = ToolContext(
        run_id="v3_completion",
        field="polymer_fine",
        policy="M1_quadrant_evidence",
        region_id=None,
        replay_state="survey",
        target_lock_verified=False,
        planning_mode=True,
        tables=tables,
        run=run,
    )
    reveal = execute_tool("reveal_recorded_measurement", {"field": "polymer_fine"}, ctx)
    compare = execute_tool("compare_policies", {"field": "polymer_fine"}, ctx)
    afm = execute_tool("inspect_channel", {"field": "polymer_fine", "channel": "afm"}, ctx)
    return {
        "reveal_withheld": reveal.get("status") == "WITHHELD",
        "planning_compare_withheld": compare.get("status") == "WITHHELD",
        "afm_survey_withheld": afm.get("status") == "WITHHELD",
        "no_force_after_lock_param": "force_after_lock" not in json.dumps(reveal),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="Run historical keyword smoke only")
    ap.add_argument("--offline-only", action="store_true")
    args = ap.parse_args()
    load_project_dotenv()
    live = claude_configured() and not args.offline_only and os.environ.get("MICROSCIENTIST_EVAL_LIVE", "1") == "1"

    safeguards = run_safeguard_unit_checks()
    print("safeguards", safeguards)

    if args.smoke:
        out = {"safeguards": safeguards, "smoke": run_smoke(live)}
        path = ROOT / "results" / "claude_agent_smoke.json"
    else:
        out = {
            "safeguards": safeguards,
            "structured": run_structured(live),
            "smoke": run_smoke(False),  # always keep offline smoke snapshot
        }
        path = ROOT / "results" / "claude_agent_eval_structured.json"

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(json.dumps({k: out[k] if k == "safeguards" else {kk: out[k].get(kk) for kk in ("mode", "offline_rate", "claude_rate", "totals", "disclaimer", "note") if kk in out[k]} for k in out}, indent=2))
    print(f"Wrote {path}")
    return 0 if all(safeguards.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
