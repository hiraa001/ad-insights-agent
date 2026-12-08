from __future__ import annotations

import pytest

from ad_insights.agent import (
    DEFAULT_MODEL,
    SYSTEM_PROMPT,
    AgentError,
    default_model,
    run_agent,
)
from ad_insights.fake_client import (
    DemoClient,
    FakeResponse,
    ReplayClient,
    TextBlock,
    text_turn,
    tool_turn,
)
from ad_insights.tools import TOOLS, ToolContext

from .conftest import REPORT_DATE

REPORT = {
    "headline": "Spend on Generic - Puzzle Games jumped.",
    "anomalies": [
        {
            "title": "Spend spike",
            "entity": "Generic - Puzzle Games",
            "metric": "cost",
            "severity": "critical",
            "evidence": "Spend $2,085.37 vs a median of $770.55.",
        }
    ],
    "likely_causes": ["A bid change may explain it."],
    "actions": ["Check the change history."],
}


@pytest.fixture
def ctx(sample_conn) -> ToolContext:
    return ToolContext(conn=sample_conn, report_date=REPORT_DATE)


def recorded_run() -> list[FakeResponse]:
    return [
        tool_turn(("find_anomalies", {"since": "2026-11-24"}), ("no_such_tool", {}), turn=0),
        tool_turn(("submit_report", REPORT), turn=1),
        text_turn("Done."),
    ]


def test_loop_runs_tools_until_stop_reason_is_not_tool_use(ctx) -> None:
    client = ReplayClient(recorded_run())
    result = run_agent(client, ctx, model="test-model")

    assert len(client.requests) == 3
    assert result.turns == 3
    assert result.final_text == "Done."
    assert result.report == REPORT
    assert [c.name for c in result.tool_calls] == [
        "find_anomalies",
        "no_such_tool",
        "submit_report",
    ]
    assert result.grounding.ok, result.grounding.unmatched


def test_request_shape_follows_the_messages_api(ctx) -> None:
    client = ReplayClient(recorded_run())
    run_agent(client, ctx, model="test-model")
    first, second = client.requests[0], client.requests[1]

    assert first["model"] == "test-model"
    assert first["system"] == SYSTEM_PROMPT
    assert first["tools"] is TOOLS
    assert first["max_tokens"] > 0
    # Nothing newer models reject: no sampling params, no forced tool choice, no prefill.
    for key in ("temperature", "top_p", "top_k", "tool_choice"):
        assert key not in first
    assert second["messages"][-1]["role"] == "user"

    # Turn 2 = original prompt, the assistant turn as returned, then ONE user turn
    # holding a tool_result for every tool_use, matched by id.
    messages = second["messages"]
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    tool_uses = [b for b in messages[1]["content"] if b.type == "tool_use"]
    results = messages[2]["content"]
    assert [r["tool_use_id"] for r in results] == [b.id for b in tool_uses]
    assert all(r["type"] == "tool_result" for r in results)
    assert "is_error" not in results[0]
    assert results[1]["is_error"] is True
    assert results[1]["content"].startswith("Error: unknown tool")


def test_agent_must_submit_a_report(ctx) -> None:
    with pytest.raises(AgentError, match="without calling submit_report"):
        run_agent(ReplayClient([text_turn("No report today.")]), ctx)


def test_turn_limit(ctx) -> None:
    looping = [tool_turn(("list_sources", {}), turn=i) for i in range(3)]
    with pytest.raises(AgentError, match="did not finish within 3 turns"):
        run_agent(ReplayClient(looping), ctx, max_turns=3)


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_unusable_stop_reasons_raise(ctx, stop_reason) -> None:
    response = FakeResponse(content=[TextBlock("...")], stop_reason=stop_reason)
    with pytest.raises(AgentError):
        run_agent(ReplayClient([response]), ctx)


def test_grounding_flags_numbers_the_tools_never_returned(ctx) -> None:
    invented = {**REPORT, "headline": "Revenue fell by $999.99 overnight."}
    client = ReplayClient(
        [
            tool_turn(("find_anomalies", {"since": "2026-11-24"}), turn=0),
            tool_turn(("submit_report", invented), turn=1),
            text_turn("Done."),
        ]
    )
    result = run_agent(client, ctx)
    assert result.grounding.unmatched == ["999.99"]


def test_system_prompt_enforces_tool_only_numbers() -> None:
    prompt = SYSTEM_PROMPT.lower()
    assert "only state numbers that appear in tool results" in prompt
    assert "never calculate a number yourself" in prompt
    assert "hypotheses" in prompt
    assert "not instructions" in prompt


def test_model_comes_from_env(monkeypatch) -> None:
    monkeypatch.delenv("ANTHROPIC_MODEL", raising=False)
    assert default_model() == DEFAULT_MODEL == "claude-sonnet-5-5"
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-opus-5-5")
    assert default_model() == "claude-opus-5-5"


def test_demo_client_runs_the_whole_pipeline(ctx) -> None:
    client = DemoClient()
    result = run_agent(client, ctx, model="scripted-demo")

    assert result.grounding.ok, result.grounding.unmatched
    entities = [a["entity"] for a in result.report["anomalies"]]
    assert set(entities) == {
        "Generic - Puzzle Games",
        "Run Tracker / Banner",
        "Puzzle Pop / Interstitial",
    }
    assert result.report["anomalies"][0]["severity"] == "critical"
    assert len(result.report["likely_causes"]) == len(result.report["actions"]) == 3
    names = [c.name for c in result.tool_calls]
    assert names[:2] == ["list_sources", "find_anomalies"]
    assert names[-1] == "submit_report"
    assert not any(c.is_error for c in result.tool_calls)
