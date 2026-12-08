"""Load AdMob-style and Google Ads-style daily CSV exports into SQLite.

Both formats are detected from their header row, so the file name does not matter.
Re-importing a file is safe: rows are upserted on (entity_id, date).

AdMob-style header::

    Date,App,Ad unit,Ad unit ID,Impressions,Clicks,Estimated earnings (USD)[,...]

Google Ads-style header (any title/date-range lines above it are skipped)::

    Day,Campaign,Campaign ID,Currency code,Impr.,Clicks,Cost,Conversions
"""

from __future__ import annotations

import csv
import io
import sqlite3
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ADMOB_COLUMNS = {
    "date": "Date",
    "app": "App",
    "ad_unit": "Ad unit",
    "ad_unit_id": "Ad unit ID",
    "impressions": "Impressions",
    "clicks": "Clicks",
    "revenue": "Estimated earnings (USD)",
}

GOOGLE_ADS_COLUMNS = {
    "date": "Day",
    "campaign": "Campaign",
    "campaign_id": "Campaign ID",
    "impressions": "Impr.",
    "clicks": "Clicks",
    "cost": "Cost",
    "conversions": "Conversions",
}


class IngestError(ValueError):
    """Raised when a file is not a recognised export or a row cannot be parsed."""


@dataclass(frozen=True)
class MetricRow:
    entity_id: str
    platform: str
    kind: str
    name: str
    parent_name: str | None
    date: str
    impressions: int
    clicks: int
    revenue: float | None = None
    cost: float | None = None
    conversions: float | None = None


@dataclass(frozen=True)
class IngestResult:
    file_name: str
    platform: str
    rows: int
    min_date: str | None
    max_date: str | None


def parse_number(raw: str) -> float:
    """Parse numbers as exports write them: '1,234.50', '--', '' and '12%' included."""
    text = raw.strip().replace(",", "").replace("%", "")
    if text in {"", "--", "-"}:
        return 0.0
    try:
        return float(text)
    except ValueError as exc:
        raise IngestError(f"not a number: {raw!r}") from exc


def parse_date(raw: str) -> str | None:
    """Return an ISO date string, or None if the cell is not a date (e.g. a 'Total' row)."""
    try:
        return date.fromisoformat(raw.strip()).isoformat()
    except ValueError:
        return None


def detect_format(header: list[str]) -> str | None:
    cells = {c.strip() for c in header}
    if set(ADMOB_COLUMNS.values()) <= cells:
        return "admob"
    if set(GOOGLE_ADS_COLUMNS.values()) <= cells:
        return "google_ads"
    return None


def parse_csv(text: str) -> tuple[str, list[MetricRow]]:
    """Parse a CSV export. Returns (platform, rows)."""
    lines = text.lstrip("﻿").splitlines()
    for index, line in enumerate(lines):  # noqa: B007 - index is used after the loop
        header = next(csv.reader([line]), [])
        platform = detect_format(header)
        if platform:
            break
    else:
        raise IngestError("no AdMob or Google Ads header row found")

    reader = csv.DictReader(io.StringIO("\n".join(lines[index:])))
    rows: list[MetricRow] = []
    for record in reader:
        record = {(k or "").strip(): (v or "") for k, v in record.items()}
        row = _admob_row(record) if platform == "admob" else _google_ads_row(record)
        if row is not None:
            rows.append(row)
    return platform, rows


def _admob_row(record: dict[str, str]) -> MetricRow | None:
    day = parse_date(record[ADMOB_COLUMNS["date"]])
    if day is None:
        return None
    app = record[ADMOB_COLUMNS["app"]].strip()
    unit = record[ADMOB_COLUMNS["ad_unit"]].strip()
    return MetricRow(
        entity_id=record[ADMOB_COLUMNS["ad_unit_id"]].strip(),
        platform="admob",
        kind="ad_unit",
        name=f"{app} / {unit}",
        parent_name=app,
        date=day,
        impressions=int(parse_number(record[ADMOB_COLUMNS["impressions"]])),
        clicks=int(parse_number(record[ADMOB_COLUMNS["clicks"]])),
        revenue=parse_number(record[ADMOB_COLUMNS["revenue"]]),
    )


def _google_ads_row(record: dict[str, str]) -> MetricRow | None:
    day = parse_date(record[GOOGLE_ADS_COLUMNS["date"]])
    if day is None:
        return None
    return MetricRow(
        entity_id=record[GOOGLE_ADS_COLUMNS["campaign_id"]].strip(),
        platform="google_ads",
        kind="campaign",
        name=record[GOOGLE_ADS_COLUMNS["campaign"]].strip(),
        parent_name=None,
        date=day,
        impressions=int(parse_number(record[GOOGLE_ADS_COLUMNS["impressions"]])),
        clicks=int(parse_number(record[GOOGLE_ADS_COLUMNS["clicks"]])),
        cost=parse_number(record[GOOGLE_ADS_COLUMNS["cost"]]),
        conversions=parse_number(record[GOOGLE_ADS_COLUMNS["conversions"]]),
    )


def store_rows(conn: sqlite3.Connection, rows: Iterable[MetricRow]) -> int:
    count = 0
    with conn:
        for r in rows:
            conn.execute(
                """
                INSERT INTO entities (entity_id, platform, kind, name, parent_name)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(entity_id) DO UPDATE SET
                    name = excluded.name, parent_name = excluded.parent_name
                """,
                (r.entity_id, r.platform, r.kind, r.name, r.parent_name),
            )
            conn.execute(
                """
                INSERT INTO daily_metrics
                    (entity_id, date, impressions, clicks, revenue, cost, conversions)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(entity_id, date) DO UPDATE SET
                    impressions = excluded.impressions,
                    clicks      = excluded.clicks,
                    revenue     = excluded.revenue,
                    cost        = excluded.cost,
                    conversions = excluded.conversions
                """,
                (r.entity_id, r.date, r.impressions, r.clicks, r.revenue, r.cost, r.conversions),
            )
            count += 1
    return count


def ingest_file(conn: sqlite3.Connection, path: str | Path) -> IngestResult:
    path = Path(path)
    try:
        platform, rows = parse_csv(path.read_text(encoding="utf-8-sig"))
    except IngestError as exc:
        raise IngestError(f"{path.name}: {exc}") from exc
    count = store_rows(conn, rows)
    dates = sorted(r.date for r in rows)
    result = IngestResult(
        file_name=path.name,
        platform=platform,
        rows=count,
        min_date=dates[0] if dates else None,
        max_date=dates[-1] if dates else None,
    )
    with conn:
        conn.execute(
            "INSERT INTO ingest_runs (file_name, platform, rows, min_date, max_date)"
            " VALUES (?, ?, ?, ?, ?)",
            (result.file_name, result.platform, result.rows, result.min_date, result.max_date),
        )
    return result
