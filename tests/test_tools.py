from __future__ import annotations

import json

import pytest

from ad_insights.tools import TOOL_NAMES, TOOLS, ToolContext, ToolError, run_tool

from .conftest import REPORT_DATE


@pytest.fixture
def ctx(sample_conn) -> ToolContext:
    return ToolContext(conn=sample_conn, report_date=REPORT_DATE)


def test_tool_definitions_are_well_formed() -> None:
    assert {
        "list_sources",
        "find_anomalies",
        "get_metric_trend",
        "compare_periods",
        "top_movers",
        "submit_report",
    } == TOOL_NAMES
    for tool in TOOLS:
        assert set(tool) == {"name", "description", "input_schema"}
        schema = tool["input_schema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert set(schema.get("required", [])) <= set(schema["properties"])


def test_list_sources_returns_json(ctx) -> None:
    data = json.loads(run_tool(ctx, "list_sources", {}))
    assert len(data["entities"]) == 6


def test_find_anomalies_returns_episodes(ctx) -> None:
    data = json.loads(run_tool(ctx, "find_anomalies", {"since": "2026-11-24"}))
    assert data["until"] == REPORT_DATE
    assert data["count"] == len(data["episodes"]) > 0
    assert data["detector"]["baseline_window_days"] == 14


def test_trend_compare_and_movers(ctx) -> None:
    trend = json.loads(
        run_tool(ctx, "get_metric_trend", {"entity": "Puzzle Pop", "metric": "ecpm", "days": 7})
    )
    assert len(trend["series"]) == 7
    comparison = json.loads(
        run_tool(
            ctx,
            "compare_periods",
            {
                "entity": "admob",
                "metric": "revenue",
                "current_start": "2026-11-24",
                "current_end": "2026-11-30",
                "previous_start": "2026-11-17",
                "previous_end": "2026-11-23",
            },
        )
    )
    assert comparison["change_pct"] is not None
    movers = json.loads(run_tool(ctx, "top_movers", {"metric": "ctr", "period": "wow"}))
    assert movers["period"] == "wow"


@pytest.mark.parametrize(
    ("name", "args", "message"),
    [
        ("nope", {}, "unknown tool"),
        ("get_metric_trend", {"entity": "Puzzle Pop"}, "missing required"),
        ("get_metric_trend", {"entity": "Brand", "metric": "ecpm", "days": 7}, "not tracked"),
        ("find_anomalies", {"since": "2026-12-05"}, "on or before"),
        ("top_movers", {"metric": "ctr", "period": "monthly"}, "'dod' or 'wow'"),
    ],
)
def test_bad_calls_raise_tool_error(ctx, name, args, message) -> None:
    with pytest.raises(ToolError, match=message):
        run_tool(ctx, name, args)


def test_submit_report_is_stored_once(ctx) -> None:
    report = {"headline": "h", "anomalies": [], "likely_causes": [], "actions": ["a"]}
    assert json.loads(run_tool(ctx, "submit_report", report)) == {"status": "received"}
    assert ctx.submitted_report == report
    with pytest.raises(ToolError, match="already submitted"):
        run_tool(ctx, "submit_report", report)
