"""The tools the agent can call: JSON schemas for the API and a dispatcher.

Each tool wraps a deterministic function from :mod:`analytics` or :mod:`anomalies`
and returns JSON text. ``submit_report`` is how the agent hands in its findings,
so the report has a fixed structure instead of free-form prose.
"""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from . import analytics
from .anomalies import DetectorConfig, detect_anomalies, group_episodes
from .metrics import ALL_METRICS

ENTITY_HELP = (
    "Ad unit or campaign name (e.g. 'Puzzle Pop / Interstitial'), its id, or a unique part of "
    "the name. compare_periods also accepts 'admob' or 'google_ads' for the platform total."
)

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_sources",
        "description": (
            "List the data available: imported files, every ad unit and campaign with its "
            "platform, the metrics tracked for it and its date range, and metric units. "
            "Call this first."
        ),
        "input_schema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "find_anomalies",
        "description": (
            "Run the rule-based detector (rolling 14-day median baseline, robust z-score and a "
            "minimum % change) from `since` up to the report date. Consecutive daily flags are "
            "merged into episodes; each episode carries the latest day's value, baseline median, "
            "% change and robust z-score. Watched: AdMob revenue, eCPM, CTR and impressions "
            "drops (zero impressions is always critical); Google Ads spend, CPC and CPA spikes "
            "and CTR and conversion drops."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "since": {"type": "string", "description": "First date to check, YYYY-MM-DD."}
            },
            "required": ["since"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_metric_trend",
        "description": (
            "Daily values of one metric for one ad unit or campaign over the `days` days ending "
            "on the report date, with min, max, mean, latest and change vs the first day."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": ENTITY_HELP},
                "metric": {"type": "string", "enum": list(ALL_METRICS)},
                "days": {"type": "integer", "minimum": 2, "maximum": 90},
            },
            "required": ["entity", "metric", "days"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compare_periods",
        "description": (
            "Compare one metric between two date ranges (inclusive) for an ad unit, a campaign "
            "or a whole platform. Ratio metrics are computed from period totals."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "entity": {"type": "string", "description": ENTITY_HELP},
                "metric": {"type": "string", "enum": list(ALL_METRICS)},
                "current_start": {"type": "string", "description": "YYYY-MM-DD"},
                "current_end": {"type": "string", "description": "YYYY-MM-DD"},
                "previous_start": {"type": "string", "description": "YYYY-MM-DD"},
                "previous_end": {"type": "string", "description": "YYYY-MM-DD"},
            },
            "required": [
                "entity",
                "metric",
                "current_start",
                "current_end",
                "previous_start",
                "previous_end",
            ],
            "additionalProperties": False,
        },
    },
    {
        "name": "top_movers",
        "description": (
            "Rank all ad units and campaigns that track `metric` by the size of its % change: "
            "'dod' compares the report date with the day before, 'wow' compares the 7 days "
            "ending on the report date with the 7 days before."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "metric": {"type": "string", "enum": list(ALL_METRICS)},
                "period": {"type": "string", "enum": ["dod", "wow"]},
                "limit": {"type": "integer", "minimum": 1, "maximum": 20},
            },
            "required": ["metric", "period"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_report",
        "description": (
            "Hand in the finished daily report. Call it exactly once, after you have the "
            "evidence. Every number in it must be copied from an earlier tool result."
        ),
        "input_schema": {
            "type": "object",
            "properties": {
                "headline": {
                    "type": "string",
                    "description": "Two or three sentences: what matters most today.",
                },
                "anomalies": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "title": {"type": "string"},
                            "entity": {"type": "string"},
                            "metric": {"type": "string"},
                            "severity": {"type": "string", "enum": ["critical", "warning", "info"]},
                            "evidence": {
                                "type": "string",
                                "description": "The numbers from tool results that show it.",
                            },
                        },
                        "required": ["title", "entity", "metric", "severity", "evidence"],
                        "additionalProperties": False,
                    },
                },
                "likely_causes": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Hypotheses, each tied to an anomaly. Not facts.",
                },
                "actions": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Concrete next steps, most urgent first.",
                },
            },
            "required": ["headline", "anomalies", "likely_causes", "actions"],
            "additionalProperties": False,
        },
    },
]

TOOL_NAMES = frozenset(t["name"] for t in TOOLS)


class ToolError(ValueError):
    """A tool call the model can recover from; returned to it as an error result."""


@dataclass
class ToolContext:
    conn: sqlite3.Connection
    report_date: str
    detector: DetectorConfig = field(default_factory=DetectorConfig)
    submitted_report: dict[str, Any] | None = None


def _require(args: dict[str, Any], *names: str) -> None:
    missing = [n for n in names if n not in args]
    if missing:
        raise ToolError(f"missing required argument(s): {', '.join(missing)}")


def run_tool(ctx: ToolContext, name: str, args: dict[str, Any]) -> str:
    """Execute one tool call and return its result as JSON text.

    Raises ToolError for bad input; the agent loop turns that into an error result.
    """
    try:
        result = _dispatch(ctx, name, args)
    except analytics.AnalyticsError as exc:
        raise ToolError(str(exc)) from exc
    return json.dumps(result, separators=(",", ":"))


def _dispatch(ctx: ToolContext, name: str, args: dict[str, Any]) -> dict[str, Any]:
    if name == "list_sources":
        return analytics.list_sources(ctx.conn)

    if name == "find_anomalies":
        _require(args, "since")
        until = analytics.to_date(ctx.report_date)
        since = analytics.to_date(args["since"])
        if since > until:
            raise ToolError("since must be on or before the report date")
        if (until - since) > timedelta(days=60):
            raise ToolError("look back at most 60 days")
        episodes = group_episodes(detect_anomalies(ctx.conn, since, until, ctx.detector))
        return {
            "since": since.isoformat(),
            "until": until.isoformat(),
            "detector": {
                "baseline_window_days": ctx.detector.window,
                "z_threshold": ctx.detector.z_threshold,
                "min_change_pct": ctx.detector.min_change_pct,
            },
            "count": len(episodes),
            "episodes": episodes,
        }

    if name == "get_metric_trend":
        _require(args, "entity", "metric", "days")
        return analytics.get_metric_trend(
            ctx.conn, str(args["entity"]), str(args["metric"]), int(args["days"]), ctx.report_date
        )

    if name == "compare_periods":
        _require(
            args,
            "entity",
            "metric",
            "current_start",
            "current_end",
            "previous_start",
            "previous_end",
        )
        return analytics.compare_periods(
            ctx.conn,
            str(args["entity"]),
            str(args["metric"]),
            args["current_start"],
            args["current_end"],
            args["previous_start"],
            args["previous_end"],
        )

    if name == "top_movers":
        _require(args, "metric", "period")
        if args["period"] not in ("dod", "wow"):
            raise ToolError("period must be 'dod' or 'wow'")
        return analytics.top_movers(
            ctx.conn,
            str(args["metric"]),
            ctx.report_date,
            args["period"],
            int(args.get("limit", 5)),
        )

    if name == "submit_report":
        _require(args, "headline", "anomalies", "likely_causes", "actions")
        if ctx.submitted_report is not None:
            raise ToolError("the report was already submitted")
        ctx.submitted_report = {
            "headline": str(args["headline"]),
            "anomalies": list(args["anomalies"]),
            "likely_causes": [str(c) for c in args["likely_causes"]],
            "actions": [str(a) for a in args["actions"]],
        }
        return {"status": "received"}

    raise ToolError(f"unknown tool {name!r}; available: {', '.join(sorted(TOOL_NAMES))}")
