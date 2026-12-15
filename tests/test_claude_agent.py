"""Unit tests for Claude agent helpers — no live API required."""
from __future__ import annotations

from studio.api.claude_agent import (
    TOOL_DEFINITIONS,
    extract_text_from_content,
    extract_thinking_from_content,
    execute_tool,
    ToolContext,
    resolve_model,
    agent_status,
    _validate_ui_action,
)
from studio.api.agent import _load_run_tables


REQUIRED_TOOLS = {
    "list_datasets",
    "inspect_channel",
    "inspect_roi",
    "find_candidate_regions",
    "compare_policies",
    "analyze_geometry",
    "analyze_elemental_evidence",
    "check_registration",
    "recommend_measurement",
    "evaluate_budget",
    "get_random_distribution",
    "get_registration_sensitivity",
    "get_provenance",
    "reveal_recorded_measurement",
    "generate_scientific_report",
}


def test_required_tools_registered():
    names = {t["name"] for t in TOOL_DEFINITIONS}
    assert REQUIRED_TOOLS.issubset(names)
    assert "ui_workspace_action" in names


def test_extract_text_skips_thinking_and_tool_use():
    class B:
        def __init__(self, type, **kw):
            self.type = type
            for k, v in kw.items():
                setattr(self, k, v)

    content = [
        B("thinking", thinking="secret plan"),
        B("text", text="Coverage is 7.1%."),
        B("tool_use", id="1", name="compare_policies", input={}),
        B("text", text=" Placement LIMITED."),
    ]
    assert extract_text_from_content(content) == "Coverage is 7.1%.\n Placement LIMITED."
    assert extract_thinking_from_content(content) == ["secret plan"]


def test_resolve_model_allowlist():
    assert resolve_model("claude-opus-5-5") == "claude-opus-5-5"
    assert resolve_model("evil-model") == resolve_model(None)
    assert resolve_model(None, review=True) in ("claude-opus-5-5", resolve_model(None, review=True))


def test_ui_action_allowlist():
    ok = _validate_ui_action({"page": "/evaluation", "field": "polymer_fine", "show_chart": "baseline"})
    assert ok["status"] == "ok"
    assert ok["action"]["page"] == "/evaluation"
    bad = _validate_ui_action({"page": "/admin", "field": "secret"})
    assert bad["status"] == "noop" or "page" in str(bad["rejected"])


def test_scoring_channel_withheld_in_survey():
    run, tables = _load_run_tables("v3_completion")
    ctx = ToolContext(
        run_id="v3_completion",
        field="polymer_fine",
        policy="M1_quadrant_evidence",
        region_id=None,
        replay_state="survey",
        tables=tables,
        run=run,
    )
    out = execute_tool("inspect_channel", {"field": "polymer_fine", "channel": "afm"}, ctx)
    assert out["status"] == "WITHHELD"
    assert out["image_bytes_returned"] is False


def test_reveal_requires_server_lock_not_agent_force():
    run, tables = _load_run_tables("v3_completion")
    ctx = ToolContext(
        run_id="v3_completion",
        field="polymer_fine",
        policy="M1_quadrant_evidence",
        region_id=None,
        replay_state="survey",
        target_lock_verified=False,
        tables=tables,
        run=run,
    )
    out = execute_tool(
        "reveal_recorded_measurement",
        {"field": "polymer_fine", "force_after_lock": True},
        ctx,
    )
    assert out["status"] == "WITHHELD"
    assert "force" in out["reason"].lower() or "lock" in out["reason"].lower()


def test_planning_mode_withholds_evaluation_metrics():
    run, tables = _load_run_tables("v3_completion")
    ctx = ToolContext(
        run_id="v3_completion",
        field="polymer_fine",
        policy="M1_quadrant_evidence",
        region_id=None,
        planning_mode=True,
        tables=tables,
        run=run,
    )
    out = execute_tool("compare_policies", {"field": "polymer_fine"}, ctx)
    assert out["status"] == "WITHHELD"
    assert out.get("planning_mode") is True


def test_experiment_display_names_and_no_silent_history_fallback():
    from studio.api.experiments import default_run, list_experiments
    from studio.api.naming import CURRENT_EXPERIMENT_ID, experiment_label

    assert experiment_label("v3_completion") == "Comprehensive Measurement Study"
    assert default_run().run_id == CURRENT_EXPERIMENT_ID
    exps = list_experiments()
    assert any(e["display_name"] == "Original Baseline Study" and e["history"] for e in exps)
    assert any(e["default"] and e["run_id"] == "v3_completion" for e in exps)


def test_compare_policies_polymer_numbers():
    run, tables = _load_run_tables("v3_completion")
    ctx = ToolContext(
        run_id="v3_completion",
        field="polymer_fine",
        policy="M1_quadrant_evidence",
        region_id=None,
        tables=tables,
        run=run,
    )
    out = execute_tool("compare_policies", {"field": "polymer_fine"}, ctx)
    by = {e["policy"]: e["coverage"] for e in out["evidence"]}
    assert abs(by["M1_quadrant_evidence"] - 0.0710) < 1e-3
    assert abs(by["M2_reliability_fusion"] - 0.0094) < 1e-3


def test_agent_status_never_leaks_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-should-not-appear")
    st = agent_status()
    blob = str(st)
    assert "sk-test" not in blob
    assert st["api_key_exposed_to_frontend"] is False


def test_ask_force_offline_endpoint():
    from fastapi.testclient import TestClient
    from studio.api.main import app

    c = TestClient(app)
    r = c.post(
        "/api/agent/ask",
        json={
            "question": "geometry orientation",
            "planning_mode": False, "force_offline": True,
            "run_id": "v3_completion",
            "field": "brass_eval",
        },
    )
    assert r.status_code == 200
    assert r.json()["claude_enabled"] is False
    assert "BLOCKED" in r.json()["answer"]


def test_agent_status_endpoint():
    from fastapi.testclient import TestClient
    from studio.api.main import app

    c = TestClient(app)
    r = c.get("/api/agent/status")
    assert r.status_code == 200
    body = r.json()
    assert "claude_configured" in body
    assert body["api_key_exposed_to_frontend"] is False
    assert "ANTHROPIC_API_KEY" not in str(body)
