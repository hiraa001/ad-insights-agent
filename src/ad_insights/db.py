"""SQLite schema and connection helpers.

The schema is deliberately plain so that BI tools (Metabase, Superset, a notebook)
can read it directly:

* ``entities``        one row per AdMob ad unit or Google Ads campaign
* ``daily_metrics``   one row per entity per day, additive metrics only
* ``ingest_runs``     one row per imported file
* ``v_daily_metrics`` a view that joins the two and adds the ratio metrics
  (CTR, eCPM, CPC, CPA), so ratios are always computed from sums, never stored.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    entity_id   TEXT PRIMARY KEY,
    platform    TEXT NOT NULL CHECK (platform IN ('admob', 'google_ads')),
    kind        TEXT NOT NULL CHECK (kind IN ('ad_unit', 'campaign')),
    name        TEXT NOT NULL,
    parent_name TEXT
);

CREATE TABLE IF NOT EXISTS daily_metrics (
    entity_id   TEXT NOT NULL REFERENCES entities(entity_id),
    date        TEXT NOT NULL,              -- ISO date, YYYY-MM-DD
    impressions INTEGER NOT NULL DEFAULT 0,
    clicks      INTEGER NOT NULL DEFAULT 0,
    revenue     REAL,                       -- AdMob estimated earnings (USD)
    cost        REAL,                       -- Google Ads spend (USD)
    conversions REAL,                       -- Google Ads conversions
    PRIMARY KEY (entity_id, date)
);

CREATE INDEX IF NOT EXISTS ix_daily_metrics_date ON daily_metrics(date);

CREATE TABLE IF NOT EXISTS ingest_runs (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    file_name   TEXT NOT NULL,
    platform    TEXT NOT NULL,
    rows        INTEGER NOT NULL,
    min_date    TEXT,
    max_date    TEXT,
    ingested_at TEXT NOT NULL DEFAULT (datetime('now'))
);

DROP VIEW IF EXISTS v_daily_metrics;
CREATE VIEW v_daily_metrics AS
SELECT
    m.date,
    e.platform,
    e.kind,
    e.entity_id,
    e.name        AS entity_name,
    e.parent_name,
    m.impressions,
    m.clicks,
    m.revenue,
    m.cost,
    m.conversions,
    CASE WHEN m.impressions > 0 THEN 100.0 * m.clicks / m.impressions END AS ctr_pct,
    CASE WHEN m.impressions > 0 THEN 1000.0 * m.revenue / m.impressions END AS ecpm,
    CASE WHEN m.clicks > 0 THEN m.cost / m.clicks END AS cpc,
    CASE WHEN m.conversions > 0 THEN m.cost / m.conversions END AS cpa
FROM daily_metrics m
JOIN entities e ON e.entity_id = m.entity_id;
"""


def connect(path: str | Path) -> sqlite3.Connection:
    """Open (and create if needed) the database, with the schema applied."""
    if str(path) != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.executescript(SCHEMA)
    return conn
