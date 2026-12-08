from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from ad_insights.db import connect
from ad_insights.ingest import MetricRow, ingest_file, store_rows
from ad_insights.sample_data import write_sample

REPORT_DATE = "2026-11-30"


@pytest.fixture(scope="session")
def sample_files(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    return write_sample(tmp_path_factory.mktemp("sample"))


@pytest.fixture
def sample_conn(sample_files: list[Path]) -> sqlite3.Connection:
    conn = connect(":memory:")
    for f in sample_files:
        ingest_file(conn, f)
    return conn


def admob_row(day: str, imps: int, clicks: int, revenue: float, unit: str = "U1") -> MetricRow:
    return MetricRow(
        entity_id=unit,
        platform="admob",
        kind="ad_unit",
        name=f"App / {unit}",
        parent_name="App",
        date=day,
        impressions=imps,
        clicks=clicks,
        revenue=revenue,
    )


def ads_row(
    day: str, imps: int, clicks: int, cost: float, conv: float, campaign: str = "C1"
) -> MetricRow:
    return MetricRow(
        entity_id=campaign,
        platform="google_ads",
        kind="campaign",
        name=f"Campaign {campaign}",
        parent_name=None,
        date=day,
        impressions=imps,
        clicks=clicks,
        cost=cost,
        conversions=conv,
    )


@pytest.fixture
def tiny_conn() -> sqlite3.Connection:
    """Two days, one ad unit and one campaign, with easy numbers."""
    conn = connect(":memory:")
    store_rows(
        conn,
        [
            admob_row("2026-11-29", 1000, 10, 5.0),
            admob_row("2026-11-30", 3000, 15, 6.0),
            ads_row("2026-11-29", 2000, 100, 50.0, 5.0),
            ads_row("2026-11-30", 2000, 80, 60.0, 4.0),
        ],
    )
    return conn
