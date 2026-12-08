from __future__ import annotations

import pytest

from ad_insights.db import connect
from ad_insights.ingest import IngestError, ingest_file, parse_csv, parse_number

ADMOB_CSV = """\
Date,App,Ad unit,Ad unit ID,Impressions,Clicks,Estimated earnings (USD),Observed eCPM (USD)
2026-11-29,Puzzle Pop,Interstitial,unit-1,"41,000",600,389.50,9.50
2026-11-30,Puzzle Pop,Interstitial,unit-1,40000,580,380.00,9.50
"""

GOOGLE_ADS_CSV = """\
Campaign report
"November 29, 2026 - November 30, 2026"
Day,Campaign,Campaign ID,Currency code,Impr.,Clicks,Cost,Conversions
2026-11-29,Brand - Search,111,USD,"6,075",494,174.18,54.34
2026-11-30,Brand - Search,111,USD,"6,100",--,"1,174.18",0
Total: Account,,,USD,"12,175",494,"1,348.36",54.34
"""


def test_parse_number_handles_export_formats() -> None:
    assert parse_number("1,234.50") == 1234.5
    assert parse_number("--") == 0.0
    assert parse_number("") == 0.0
    assert parse_number("12%") == 12.0
    with pytest.raises(IngestError):
        parse_number("abc")


def test_parse_admob_export() -> None:
    platform, rows = parse_csv(ADMOB_CSV)
    assert platform == "admob"
    assert len(rows) == 2
    first = rows[0]
    assert first.name == "Puzzle Pop / Interstitial"
    assert first.entity_id == "unit-1"
    assert first.impressions == 41000
    assert first.revenue == 389.5
    assert first.cost is None


def test_parse_google_ads_export_skips_preamble_and_total_row() -> None:
    platform, rows = parse_csv(GOOGLE_ADS_CSV)
    assert platform == "google_ads"
    assert [r.date for r in rows] == ["2026-11-29", "2026-11-30"]
    assert rows[0].impressions == 6075
    assert rows[1].clicks == 0  # "--" means zero
    assert rows[1].cost == 1174.18
    assert rows[0].revenue is None


def test_unknown_format_is_rejected() -> None:
    with pytest.raises(IngestError, match="no AdMob or Google Ads header"):
        parse_csv("a,b,c\n1,2,3\n")


def test_ingest_is_idempotent_and_logged(tmp_path) -> None:
    path = tmp_path / "admob.csv"
    path.write_text(ADMOB_CSV, encoding="utf-8")
    conn = connect(":memory:")
    first = ingest_file(conn, path)
    ingest_file(conn, path)

    assert first.rows == 2
    assert (first.min_date, first.max_date) == ("2026-11-29", "2026-11-30")
    assert conn.execute("SELECT COUNT(*) FROM daily_metrics").fetchone()[0] == 2
    assert conn.execute("SELECT COUNT(*) FROM ingest_runs").fetchone()[0] == 2

    path.write_text(ADMOB_CSV.replace("380.00", "100.00"), encoding="utf-8")
    ingest_file(conn, path)
    revenue = conn.execute(
        "SELECT revenue FROM daily_metrics WHERE date = '2026-11-30'"
    ).fetchone()[0]
    assert revenue == 100.0  # re-import updates the row instead of duplicating it


def test_view_computes_ratios(tmp_path) -> None:
    path = tmp_path / "ads.csv"
    path.write_text(GOOGLE_ADS_CSV, encoding="utf-8")
    conn = connect(":memory:")
    ingest_file(conn, path)
    row = conn.execute(
        "SELECT ctr_pct, cpc, cpa FROM v_daily_metrics WHERE date = '2026-11-29'"
    ).fetchone()
    assert row["ctr_pct"] == pytest.approx(100 * 494 / 6075)
    assert row["cpc"] == pytest.approx(174.18 / 494)
    assert row["cpa"] == pytest.approx(174.18 / 54.34)


def test_sample_files_load(sample_conn) -> None:
    n_entities = sample_conn.execute("SELECT COUNT(*) FROM entities").fetchone()[0]
    n_rows = sample_conn.execute("SELECT COUNT(*) FROM daily_metrics").fetchone()[0]
    assert n_entities == 6
    assert n_rows == 6 * 60
