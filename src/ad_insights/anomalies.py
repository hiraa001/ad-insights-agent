"""Rule-based anomaly detection with a rolling-median baseline.

For each entity, metric and day we compare the value with the previous ``window``
days (the current day is never part of its own baseline):

* baseline   = median of the window
* spread     = MAD (median absolute deviation), scaled by 1.4826 to match a std-dev
* robust z   = (value - baseline) / spread

A day is flagged when the move is in the direction we care about for that metric
(revenue going down is bad, spend going up is bad), the change against the
baseline is at least ``min_change_pct``, and the robust z-score is past
``z_threshold``. When the spread is zero (a perfectly flat history) only the
percentage rule applies. Median and MAD are used instead of mean and standard
deviation so that one earlier outlier does not hide the next one.

An ad unit or campaign with zero impressions on a day where its baseline is
above zero is always flagged as critical.
"""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from datetime import date, timedelta
from statistics import median
from typing import Any, Literal

from .analytics import Entity, list_entities, to_date
from .metrics import compute, rounded

Direction = Literal["drop", "spike"]

# Which way is "bad" for each metric we watch, per platform.
WATCHED: dict[str, dict[str, Direction]] = {
    "admob": {"revenue": "drop", "ecpm": "drop", "ctr": "drop", "impressions": "drop"},
    "google_ads": {
        "cost": "spike",
        "cpc": "spike",
        "cpa": "spike",
        "ctr": "drop",
        "conversions": "drop",
    },
}

MAD_SCALE = 1.4826


@dataclass(frozen=True)
class DetectorConfig:
    window: int = 14
    min_history: int = 7
    z_threshold: float = 3.5
    min_change_pct: float = 20.0
    critical_change_pct: float = 50.0


@dataclass(frozen=True)
class Anomaly:
    date: str
    entity_id: str
    entity: str
    platform: str
    metric: str
    kind: str  # "drop", "spike" or "zero_impressions"
    severity: str  # "critical" or "warning"
    value: float | int | None
    baseline_median: float | int | None
    change_pct: float | None
    robust_z: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def robust_score(value: float, history: list[float]) -> tuple[float, float, float | None]:
    """Return (median, change_pct, robust_z) of ``value`` against ``history``."""
    base = median(history)
    mad = median(abs(h - base) for h in history) * MAD_SCALE
    change = 100.0 * (value - base) / abs(base) if base else 0.0
    z = (value - base) / mad if mad > 0 else None
    return base, change, z


def _is_flagged(direction: Direction, change: float, z: float | None, cfg: DetectorConfig) -> bool:
    if direction == "drop":
        return change <= -cfg.min_change_pct and (z is None or z <= -cfg.z_threshold)
    return change >= cfg.min_change_pct and (z is None or z >= cfg.z_threshold)


def detect_anomalies(
    conn: sqlite3.Connection,
    since: str | date,
    until: str | date,
    config: DetectorConfig | None = None,
) -> list[Anomaly]:
    cfg = config or DetectorConfig()
    start, end = to_date(since), to_date(until)
    load_from = start - timedelta(days=cfg.window)
    found: list[Anomaly] = []

    for entity in list_entities(conn):
        rows = conn.execute(
            """
            SELECT date, impressions, clicks, revenue, cost, conversions FROM daily_metrics
            WHERE entity_id = ? AND date BETWEEN ? AND ? ORDER BY date
            """,
            (entity.entity_id, load_from.isoformat(), end.isoformat()),
        ).fetchall()
        by_date = {r["date"]: dict(r) for r in rows}
        watched = WATCHED[entity.platform]

        day = start
        while day <= end:
            today = by_date.get(day.isoformat())
            window_days = [day - timedelta(days=i) for i in range(cfg.window, 0, -1)]
            history_rows = [by_date[d.isoformat()] for d in window_days if d.isoformat() in by_date]
            if today is not None and len(history_rows) >= cfg.min_history:
                found.extend(_check_day(entity, day, today, history_rows, watched, cfg))
            day += timedelta(days=1)

    severity_rank = {"critical": 0, "warning": 1}
    found.sort(key=lambda a: (a.date, severity_rank[a.severity], a.entity))
    return found


def _check_day(
    entity: Entity,
    day: date,
    today: dict[str, Any],
    history_rows: list[dict[str, Any]],
    watched: dict[str, Direction],
    cfg: DetectorConfig,
) -> list[Anomaly]:
    base_imps = median(r["impressions"] for r in history_rows)
    if today["impressions"] == 0 and base_imps > 0:
        return [
            Anomaly(
                date=day.isoformat(),
                entity_id=entity.entity_id,
                entity=entity.name,
                platform=entity.platform,
                metric="impressions",
                kind="zero_impressions",
                severity="critical",
                value=0,
                baseline_median=rounded("impressions", base_imps),
                change_pct=-100.0,
                robust_z=None,
            )
        ]

    out = []
    for metric, direction in watched.items():
        value = compute(metric, today)
        history = [v for v in (compute(metric, r) for r in history_rows) if v is not None]
        if value is None or len(history) < cfg.min_history:
            continue
        base, change, z = robust_score(value, history)
        if not _is_flagged(direction, change, z, cfg):
            continue
        out.append(
            Anomaly(
                date=day.isoformat(),
                entity_id=entity.entity_id,
                entity=entity.name,
                platform=entity.platform,
                metric=metric,
                kind=direction,
                severity="critical" if abs(change) >= cfg.critical_change_pct else "warning",
                value=rounded(metric, value),
                baseline_median=rounded(metric, base),
                change_pct=round(change, 1),
                robust_z=round(z, 1) if z is not None else None,
            )
        )
    return out


def group_episodes(anomalies: list[Anomaly], max_gap_days: int = 1) -> list[dict[str, Any]]:
    """Merge daily flags for the same entity and metric into one episode.

    Flags up to ``max_gap_days`` apart belong to the same episode (a weekend can
    hide one day of a longer problem).

    The latest day's numbers are reported, plus when the episode started.
    """
    episodes: dict[tuple[str, str, str], dict[str, Any]] = {}
    for a in sorted(anomalies, key=lambda a: a.date):
        key = (a.entity_id, a.metric, a.kind)
        ep = episodes.get(key)
        if ep and to_date(a.date) - to_date(ep["last_date"]) <= timedelta(days=max_gap_days + 1):
            ep.update(last_date=a.date, days_flagged=ep["days_flagged"] + 1, latest=a.to_dict())
            if a.severity == "critical":
                ep["severity"] = "critical"
            continue
        if ep:  # a gap: keep the earlier episode under a unique key
            episodes[(*key[:2], f"{key[2]}@{ep['first_date']}")] = ep
        episodes[key] = {
            "entity": a.entity,
            "entity_id": a.entity_id,
            "platform": a.platform,
            "metric": a.metric,
            "kind": a.kind,
            "severity": a.severity,
            "first_date": a.date,
            "last_date": a.date,
            "days_flagged": 1,
            "latest": a.to_dict(),
        }
    rank = {"critical": 0, "warning": 1}
    return sorted(
        episodes.values(),
        key=lambda e: (e["last_date"], -rank[e["severity"]], abs(e["latest"]["change_pct"] or 0)),
        reverse=True,
    )
