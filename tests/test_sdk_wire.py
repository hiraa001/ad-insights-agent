"""Run the agent loop through the real Anthropic SDK against a mocked HTTP transport.

This checks the wire format end to end without a network call or an API key: the
SDK parses our mocked Messages API responses into its own block types, and the
follow-up request body carries the assistant turn and the tool_result blocks.
"""

from __future__ import annotations

import json

import pytest

from ad_insights.agent import run_agent
from ad_insights.tools import ToolContext

from .conftest import REPORT_DATE

anthropic = pytest.importorskip("anthropic")
httpx2 = pytest.importorskip("httpx2")

REPORT = {
    "headline": "Run Tracker / Banner served no impressions.",
    "anomalies": [],
    "likely_causes": [],
    "actions": ["Check the ad unit."],
}


def _message(content: list[dict], stop_reason: str) -> dict:
    return {
        "id": "msg_test",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-5-5",
        "content": content,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {"input_tokens": 100, "output_tokens": 20},
    }


RESPONSES = [
    _message(
        [
            {"type": "text", "text": "Checking the data."},
            {"type": "tool_use", "id": "toolu_1", "name": "list_sources", "input": {}},
            {
                "type": "tool_use",
                "id": "toolu_2",
                "name": "find_anomalies",
                "input": {"since": "2026-11-24"},
            },
        ],
        "tool_use",
    ),
    _message(
        [{"type": "tool_use", "id": "toolu_3", "name": "submit_report", "input": REPORT}],
        "tool_use",
    ),
    _message([{"type": "text", "text": "Report submitted."}], "end_turn"),
]


def test_agent_loop_over_the_real_sdk(sample_conn) -> None:
    bodies: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith("/v1/messages")
        bodies.append(json.loads(request.content))
        return httpx2.Response(200, json=RESPONSES[len(bodies) - 1])

    client = anthropic.Anthropic(
        api_key="test-key",
        max_retries=0,
        http_client=httpx2.Client(transport=httpx2.MockTransport(handler)),
    )
    ctx = ToolContext(conn=sample_conn, report_date=REPORT_DATE)
    result = run_agent(client, ctx, model="claude-sonnet-5-5")

    assert result.final_text == "Report submitted."
    assert result.report == REPORT
    assert (result.input_tokens, result.output_tokens) == (300, 60)

    first, second = bodies[0], bodies[1]
    assert first["model"] == "claude-sonnet-5-5"
    assert {t["name"] for t in first["tools"]} >= {"find_anomalies", "submit_report"}
    assert "temperature" not in first and "tool_choice" not in first

    assistant, user = second["messages"][1], second["messages"][2]
    assert assistant["role"] == "assistant"
    assert [b["type"] for b in assistant["content"]] == ["text", "tool_use", "tool_use"]
    assert user["role"] == "user"
    assert [b["tool_use_id"] for b in user["content"]] == ["toolu_1", "toolu_2"]
    assert all(b["type"] == "tool_result" for b in user["content"])
