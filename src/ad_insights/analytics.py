"""Deterministic analytics over the SQLite store.

Every number the agent is allowed to quote comes from a function in this module
(or from :mod:`ad_insights.anomalies`), called through a tool.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from typing import Any, Literal

from .metrics import ADDITIVE, PLATFORM_METRICS, UNITS, compute, pct_change, rounded

Period = Literal["dod", "wow"]
PLATFORMS = tuple(PLATFORM_METRICS)


class AnalyticsError(ValueError):
    """A bad request: unknown entity, metric not tracked for a platform, bad dates."""


@dataclass(frozen=True)
class Entity:
    entity_id: str
    platform: str
    kind: str
    name: str
    parent_name: str | None


def to_date(value: str | date) -> date:
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(value)
    except ValueError as exc:
        raise AnalyticsError(f"not an ISO date (YYYY-MM-DD): {value!r}") from exc


def list_entities(conn: sqlite3.Connection) -> list[Entity]:
    rows = conn.execute(
        "SELECT entity_id, platform, kind, name, parent_name FROM entities ORDER BY platform, name"
    ).fetchall()
    return [Entity(**dict(r)) for r in rows]


def resolve_entity(conn: sqlite3.Connection, ref: str) -> Entity:
    """Find an entity by id, exact name, or a unique case-insensitive name fragment."""
    needle = ref.strip().lower()
    entities = list_entities(conn)
    for e in entities:
        if needle in (e.entity_id.lower(), e.name.lower()):
            return e
    matches = [e for e in entities if needle in e.name.lower()]
    if len(matches) == 1:
        return matches[0]
    if not matches:
        known = ", ".join(e.name for e in entities)
        raise AnalyticsError(f"unknown entity {ref!r}. Known entities: {known}")
    names = ", ".join(e.name for e in matches)
    raise AnalyticsError(f"entity {ref!r} is ambiguous: {names}")


def resolve_scope(conn: sqlite3.Connection, ref: str) -> tuple[str, list[Entity]]:
    """An entity reference, or a platform name ('admob' / 'google_ads') for its total."""
    if ref.strip().lower() in PLATFORMS:
        platform = ref.strip().lower()
        members = [e for e in list_entities(conn) if e.platform == platform]
        if not members:
            raise AnalyticsError(f"no data for platform {platform!r}")
        return f"All {platform} entities", members
    entity = resolve_entity(conn, ref)
    return entity.name, [entity]


def check_metric(platform: str, metric: str) -> None:
    if metric not in PLATFORM_METRICS[platform]:
        allowed = ", ".join(PLATFORM_METRICS[platform])
        raise AnalyticsError(
            f"metric {metric!r} is not tracked for {platform}; use one of {allowed}"
        )


def period_sums(
    conn: sqlite3.Connection, entity_ids: list[str], start: date, end: date
) -> dict[str, float | None] | None:
    """Sum the additive columns over [start, end]. None if there are no rows at all."""
    marks = ",".join("?" * len(entity_ids))
    row = conn.execute(
        f"""
        SELECT COUNT(*) AS n, SUM(impressions) AS impressions, SUM(clicks) AS clicks,
               SUM(revenue) AS revenue, SUM(cost) AS cost, SUM(conversions) AS conversions
        FROM daily_metrics
        WHERE entity_id IN ({marks}) AND date BETWEEN ? AND ?
        """,
        (*entity_ids, start.isoformat(), end.isoformat()),
    ).fetchone()
    if not row["n"]:
        return None
    return {k: row[k] for k in ADDITIVE}


def daily_series(
    conn: sqlite3.Connection, entity_id: str, metric: str, start: date, end: date
) -> list[tuple[str, float | None]]:
    rows = conn.execute(
        """
        SELECT date, impressions, clicks, revenue, cost, conversions
        FROM daily_metrics WHERE entity_id = ? AND date BETWEEN ? AND ? ORDER BY date
        """,
        (entity_id, start.isoformat(), end.isoformat()),
    ).fetchall()
    return [(r["date"], compute(metric, dict(r))) for r in rows]


def get_metric_trend(
    conn: sqlite3.Connection, entity_ref: str, metric: str, days: int, end_date: str | date
) -> dict[str, Any]:
    if not 2 <= days <= 90:
        raise AnalyticsError("days must be between 2 and 90")
    entity = resolve_entity(conn, entity_ref)
    check_metric(entity.platform, metric)
    end = to_date(end_date)
    start = end - timedelta(days=days - 1)
    series = [
        (d, rounded(metric, v)) for d, v in daily_series(conn, entity.entity_id, metric, start, end)
    ]
    values = [v for _, v in series if v is not None]
    if not values:
        raise AnalyticsError(f"no {metric} data for {entity.name} between {start} and {end}")
    first, latest = values[0], values[-1]
    return {
        "entity": entity.name,
        "entity_id": entity.entity_id,
        "metric": metric,
        "unit": UNITS[metric],
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "series": [{"date": d, "value": v} for d, v in series],
        "summary": {
            "latest": latest,
            "min": min(values),
            "max": max(values),
            "mean": rounded(metric, sum(values) / len(values)),
            "change_vs_first_day_pct": pct_change(latest, first),
        },
    }


def compare_periods(
    conn: sqlite3.Connection,
    entity_ref: str,
    metric: str,
    current_start: str | date,
    current_end: str | date,
    previous_start: str | date,
    previous_end: str | date,
) -> dict[str, Any]:
    label, members = resolve_scope(conn, entity_ref)
    check_metric(members[0].platform, metric)
    cs, ce, ps, pe = (
        to_date(d) for d in (current_start, current_end, previous_start, previous_end)
    )
    if cs > ce or ps > pe:
        raise AnalyticsError("each period's start must be on or before its end")
    ids = [m.entity_id for m in members]
    cur_sums, prev_sums = period_sums(conn, ids, cs, ce), period_sums(conn, ids, ps, pe)
    cur = compute(metric, cur_sums) if cur_sums else None
    prev = compute(metric, prev_sums) if prev_sums else None
    return {
        "scope": label,
        "metric": metric,
        "unit": UNITS[metric],
        "current": {"start": cs.isoformat(), "end": ce.isoformat(), "value": rounded(metric, cur)},
        "previous": {
            "start": ps.isoformat(),
            "end": pe.isoformat(),
            "value": rounded(metric, prev),
        },
        "change_pct": pct_change(cur, prev),
    }


def period_windows(end: date, period: Period) -> tuple[date, date, date, date]:
    """(current_start, current_end, previous_start, previous_end) for DoD or WoW.

    DoD compares the day with the day before. WoW compares the 7 days ending on
    ``end`` with the 7 days before them.
    """
    if period == "dod":
        prev = end - timedelta(days=1)
        return end, end, prev, prev
    if period == "wow":
        cs = end - timedelta(days=6)
        return cs, end, cs - timedelta(days=7), cs - timedelta(days=1)
    raise AnalyticsError("period must be 'dod' or 'wow'")


def change_over(
    conn: sqlite3.Connection, entity_ids: list[str], metric: str, end: date, period: Period
) -> tuple[float | None, float | None, float | None]:
    """(current, previous, change_pct) for a metric over a DoD or WoW window, unrounded."""
    cs, ce, ps, pe = period_windows(end, period)
    cur_sums, prev_sums = (
        period_sums(conn, entity_ids, cs, ce),
        period_sums(conn, entity_ids, ps, pe),
    )
    cur = compute(metric, cur_sums) if cur_sums else None
    prev = compute(metric, prev_sums) if prev_sums else None
    return cur, prev, pct_change(cur, prev)


def top_movers(
    conn: sqlite3.Connection,
    metric: str,
    end_date: str | date,
    period: Period = "dod",
    limit: int = 5,
) -> dict[str, Any]:
    """Entities ranked by the absolute % change of a metric (biggest movers first)."""
    if not any(metric in m for m in PLATFORM_METRICS.values()):
        raise AnalyticsError(f"unknown metric {metric!r}")
    end = to_date(end_date)
    movers = []
    for e in list_entities(conn):
        if metric not in PLATFORM_METRICS[e.platform]:
            continue
        cur, prev, change = change_over(conn, [e.entity_id], metric, end, period)
        if change is None:
            continue
        movers.append(
            {
                "entity": e.name,
                "platform": e.platform,
                "current": rounded(metric, cur),
                "previous": rounded(metric, prev),
                "change_pct": change,
            }
        )
    movers.sort(key=lambda m: abs(m["change_pct"]), reverse=True)
    cs, ce, ps, pe = period_windows(end, period)
    return {
        "metric": metric,
        "unit": UNITS[metric],
        "period": period,
        "current_window": f"{cs} to {ce}",
        "previous_window": f"{ps} to {pe}",
        "movers": movers[: max(1, min(limit, 20))],
    }


def platform_kpis(conn: sqlite3.Connection, end_date: str | date) -> list[dict[str, Any]]:
    """Per-platform totals for the report date with DoD and WoW changes (for the KPI header)."""
    end = to_date(end_date)
    out = []
    entities = list_entities(conn)
    for platform, metrics in PLATFORM_METRICS.items():
        ids = [e.entity_id for e in entities if e.platform == platform]
        if not ids:
            continue
        for metric in metrics:
            cur, _, dod = change_over(conn, ids, metric, end, "dod")
            _, _, wow = change_over(conn, ids, metric, end, "wow")
            out.append(
                {
                    "platform": platform,
                    "metric": metric,
                    "value": rounded(metric, cur),
                    "dod_pct": dod,
                    "wow_pct": wow,
                }
            )
    return out


def list_sources(conn: sqlite3.Connection) -> dict[str, Any]:
    entities = []
    for e in list_entities(conn):
        row = conn.execute(
            "SELECT MIN(date) AS first, MAX(date) AS last, COUNT(*) AS days"
            " FROM daily_metrics WHERE entity_id = ?",
            (e.entity_id,),
        ).fetchone()
        entities.append(
            {
                **asdict(e),
                "metrics": list(PLATFORM_METRICS[e.platform]),
                "first_date": row["first"],
                "last_date": row["last"],
                "days": row["days"],
            }
        )
    files = [
        dict(r)
        for r in conn.execute(
            "SELECT file_name, platform, rows, min_date, max_date FROM ingest_runs"
            " WHERE id IN (SELECT MAX(id) FROM ingest_runs GROUP BY file_name) ORDER BY file_name"
        ).fetchall()
    ]
    return {"files": files, "entities": entities, "units": UNITS}
