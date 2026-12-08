"""Stand-ins for the Anthropic client, for tests and ``--demo`` mode.

Both expose ``client.messages.create(**kwargs)`` and return objects shaped like
SDK responses (``content`` blocks with ``type``, ``stop_reason``, ``usage``), so
the real agent loop and real tools run unchanged. No network calls are made.

* :class:`ReplayClient` returns a fixed list of recorded turns, in order.
* :class:`DemoClient` is a scripted analyst. It makes the tool calls a live run
  typically makes (sources and anomalies, then a trend and a period comparison for
  each problem) and fills report templates from the tool results it gets back.
  It is not a language model: it shows the pipeline, not Claude's judgement.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

from .analytics import to_date
from .metrics import LABELS


@dataclass
class TextBlock:
    text: str
    type: str = "text"


@dataclass
class ToolUseBlock:
    id: str
    name: str
    input: dict[str, Any]
    type: str = "tool_use"


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class FakeResponse:
    content: list[Any]
    stop_reason: str
    model: str = "scripted-demo"
    usage: Usage = field(default_factory=Usage)


def tool_turn(*calls: tuple[str, dict[str, Any]], turn: int = 0) -> FakeResponse:
    blocks = [
        ToolUseBlock(f"toolu_demo_{turn}_{i}", name, args) for i, (name, args) in enumerate(calls)
    ]
    return FakeResponse(content=blocks, stop_reason="tool_use")


def text_turn(text: str) -> FakeResponse:
    return FakeResponse(content=[TextBlock(text)], stop_reason="end_turn")


class _Messages:
    def __init__(self, owner: _BaseClient) -> None:
        self._owner = owner

    def create(self, **kwargs: Any) -> FakeResponse:
        # Snapshot the message list: the agent keeps appending to the same list object.
        request = {**kwargs, "messages": list(kwargs.get("messages", []))}
        self._owner.requests.append(request)
        return self._owner.next_response(request)


class _BaseClient:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.messages = _Messages(self)

    def next_response(self, request: dict[str, Any]) -> FakeResponse:
        raise NotImplementedError


class ReplayClient(_BaseClient):
    """Returns pre-recorded responses one by one."""

    def __init__(self, responses: list[FakeResponse]) -> None:
        super().__init__()
        self._responses = list(responses)

    def next_response(self, request: dict[str, Any]) -> FakeResponse:
        if not self._responses:
            raise AssertionError("ReplayClient ran out of recorded responses")
        return self._responses.pop(0)


def tool_results_by_name(messages: list[dict[str, Any]]) -> dict[str, list[tuple[dict, Any]]]:
    """Pair every tool_use in the conversation with its (parsed) tool_result."""
    uses: dict[str, tuple[str, dict]] = {}
    out: dict[str, list[tuple[dict, Any]]] = {}
    for message in messages:
        content = message["content"]
        if isinstance(content, str):
            continue
        for block in content:
            if getattr(block, "type", None) == "tool_use":
                uses[block.id] = (block.name, block.input)
            elif isinstance(block, dict) and block.get("type") == "tool_result":
                name, args = uses[block["tool_use_id"]]
                if block.get("is_error"):
                    continue
                out.setdefault(name, []).append((args, json.loads(block["content"])))
    return out


# What to look at first when one entity has several flagged metrics.
PRIMARY_METRIC = ["impressions", "cost", "revenue", "conversions", "ecpm", "ctr", "cpc", "cpa"]
WOW_METRIC = {"admob": "revenue", "google_ads": "cost"}


def _fmt(metric: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if metric in ("revenue", "cost", "ecpm", "cpc", "cpa"):
        return f"${value:,.2f}"
    if metric == "ctr":
        return f"{value:.2f}%"
    if metric == "conversions":
        return f"{value:,.1f}"
    return f"{int(value):,}"


def _signed(pct: float | None) -> str:
    return "n/a" if pct is None else f"{pct:+.1f}%"


class DemoClient(_BaseClient):
    """A scripted analyst that drives the real tools. See the module docstring."""

    def __init__(self, max_problems: int = 4) -> None:
        super().__init__()
        self.max_problems = max_problems

    def next_response(self, request: dict[str, Any]) -> FakeResponse:
        messages = request["messages"]
        turn = sum(1 for m in messages if m["role"] == "assistant")
        prompt = messages[0]["content"]
        report_date, since = _dates_from_prompt(prompt)
        results = tool_results_by_name(messages)

        if turn == 0:
            return tool_turn(("list_sources", {}), ("find_anomalies", {"since": since}), turn=0)
        if turn == 1:
            return tool_turn(*self._investigate(results, report_date), turn=1)
        if turn == 2:
            report = self._compose(results, report_date)
            return tool_turn(("submit_report", report), turn=2)
        return text_turn("Report submitted.")

    def _problems(self, results: dict[str, list]) -> list[list[dict[str, Any]]]:
        """Episodes grouped per entity, most severe entity first."""
        episodes = results["find_anomalies"][0][1]["episodes"]
        grouped: dict[str, list[dict[str, Any]]] = {}
        for ep in episodes:
            grouped.setdefault(ep["entity"], []).append(ep)
        for eps in grouped.values():
            eps.sort(key=lambda e: PRIMARY_METRIC.index(e["metric"]))
        ordered = sorted(
            grouped.values(),
            key=lambda eps: (
                min(0 if e["severity"] == "critical" else 1 for e in eps),
                -max(abs(e["latest"]["change_pct"] or 0) for e in eps),
            ),
        )
        return ordered[: self.max_problems]

    def _investigate(self, results: dict[str, list], report_date: str) -> list[tuple[str, dict]]:
        calls: list[tuple[str, dict]] = []
        end = to_date(report_date)
        cs, ps = end - timedelta(days=6), end - timedelta(days=13)
        for eps in self._problems(results):
            primary = eps[0]
            calls.append(
                (
                    "get_metric_trend",
                    {"entity": primary["entity"], "metric": primary["metric"], "days": 14},
                )
            )
        for platform, metric in WOW_METRIC.items():
            calls.append(
                (
                    "compare_periods",
                    {
                        "entity": platform,
                        "metric": metric,
                        "current_start": cs.isoformat(),
                        "current_end": end.isoformat(),
                        "previous_start": ps.isoformat(),
                        "previous_end": (cs - timedelta(days=1)).isoformat(),
                    },
                )
            )
        calls.append(("top_movers", {"metric": "revenue", "period": "dod", "limit": 3}))
        return calls

    def _compose(self, results: dict[str, list], report_date: str) -> dict[str, Any]:
        trends = {(a["entity"], a["metric"]): r for a, r in results.get("get_metric_trend", [])}
        anomalies, causes, actions = [], [], []
        for eps in self._problems(results):
            primary = eps[0]
            entity, metric = primary["entity"], primary["metric"]
            parts = [_evidence(e) for e in eps]
            trend = trends.get((entity, metric))
            if trend:
                s = trend["summary"]
                parts.append(
                    f"14-day range {_fmt(metric, s['min'])} to {_fmt(metric, s['max'])}, "
                    f"mean {_fmt(metric, s['mean'])}."
                )
            severity = "critical" if any(e["severity"] == "critical" for e in eps) else "warning"
            anomalies.append(
                {
                    "title": _title(primary),
                    "entity": entity,
                    "metric": LABELS[metric],
                    "severity": severity,
                    "evidence": " ".join(parts),
                }
            )
            cause, action = _playbook(eps)
            causes.append(cause)
            actions.append(action)

        wow = {a["entity"]: r for a, r in results.get("compare_periods", [])}
        context = []
        if "admob" in wow:
            r = wow["admob"]
            context.append(
                f"AdMob revenue for the last 7 days is {_fmt('revenue', r['current']['value'])} "
                f"({_signed(r['change_pct'])} week over week)."
            )
        if "google_ads" in wow:
            r = wow["google_ads"]
            context.append(
                f"Google Ads spend is {_fmt('cost', r['current']['value'])} "
                f"({_signed(r['change_pct'])} week over week)."
            )

        if anomalies:
            lead = anomalies[0]
            headline = f"{lead['title']} is the most urgent issue on {report_date}. " + " ".join(
                context
            )
        else:
            headline = f"No anomalies on {report_date}. " + " ".join(context)
        return {
            "headline": headline.strip(),
            "anomalies": anomalies,
            "likely_causes": causes,
            "actions": actions,
        }


def _dates_from_prompt(prompt: str) -> tuple[str, str]:
    dates = re.findall(r"\d{4}-\d{2}-\d{2}", prompt)
    return dates[0], dates[1]


def _title(ep: dict[str, Any]) -> str:
    entity, metric, kind = ep["entity"], ep["metric"], ep["kind"]
    if kind == "zero_impressions":
        return f"{entity} served no impressions"
    label = LABELS[metric]
    if kind == "spike":
        return f"{label} spike on {entity}"
    return f"{label} drop on {entity}"


def _evidence(ep: dict[str, Any]) -> str:
    a, metric = ep["latest"], ep["metric"]
    since = "" if ep["first_date"] == ep["last_date"] else f" (flagged since {ep['first_date']})"
    z = "" if a["robust_z"] is None else f", robust z {a['robust_z']}"
    return (
        f"{LABELS[metric]} {_fmt(metric, a['value'])} on {a['date']} vs 14-day median "
        f"{_fmt(metric, a['baseline_median'])} ({_signed(a['change_pct'])}{z}){since}."
    )


def _playbook(eps: list[dict[str, Any]]) -> tuple[str, str]:
    """Hypothesis and action templates for one entity's episodes. Hypotheses, not diagnoses."""
    ep = eps[0]
    by_metric = {e["metric"]: e for e in eps}
    entity, kind, metric = ep["entity"], ep["kind"], ep["metric"]
    base = _fmt(metric, ep["latest"]["baseline_median"])
    if kind == "zero_impressions":
        return (
            f"{entity} going from a median of {base} impressions to none in one day is "
            "consistent with the app no longer requesting ads: a release that broke the ad "
            "SDK call, a paused or deleted ad unit, or a policy restriction.",
            f"Today: check {entity} in AdMob for a disabled unit or policy issue, then test "
            "an ad request on the latest app build.",
        )
    if metric in ("revenue", "ecpm") and "ecpm" in by_metric and "impressions" not in by_metric:
        return (
            f"Revenue on {entity} fell together with eCPM while its impressions were not "
            "flagged, which points at price rather than traffic: a mediation or floor-price "
            "change, or a demand source bidding less, could explain it.",
            f"Compare eCPM by ad source for {entity} since {ep['first_date']} and review any "
            "mediation or floor-price change made around that date.",
        )
    if metric in ("cost", "cpc", "cpa") and "cpc" in by_metric:
        cpc_base = _fmt("cpc", by_metric["cpc"]["latest"]["baseline_median"])
        return (
            f"Spend on {entity} rose with a CPC spike, so each click cost more; a bid "
            "strategy or budget change, or new competition in the auction, may be behind it.",
            f"Check the change history and auction insights for {entity}; if no change was "
            f"intended, cap bids until CPC is back near its median of {cpc_base}.",
        )
    if metric in ("cost", "cpc", "cpa"):
        return (
            f"Higher {LABELS[metric]} on {entity} may come from a budget or bid change, or from "
            "more expensive traffic.",
            f"Review the change history for {entity} and compare it with the median of {base}.",
        )
    if metric == "impressions":
        return (
            f"Lower impressions on {entity} could come from lower fill, fewer sessions or an "
            "ad placement that is shown less often.",
            f"Compare requests, match rate and active users for {entity} over the same days.",
        )
    return (
        f"The {LABELS[metric]} move on {entity} may reflect a change in creative, targeting "
        "or audience mix.",
        f"Review recent creative and targeting changes for {entity}.",
    )
