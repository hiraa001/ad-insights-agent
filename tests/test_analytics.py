from __future__ import annotations

from datetime import date

import pytest

from ad_insights import analytics
from ad_insights.analytics import AnalyticsError
from ad_insights.metrics import compute, pct_change, rounded


def test_ratios_are_computed_from_sums_not_averaged() -> None:
    # Day 1: eCPM 5.00 on 1,000 imps. Day 2: eCPM 2.00 on 3,000 imps.
    sums = {"impressions": 4000, "clicks": 25, "revenue": 11.0}
    assert compute("ecpm", sums) == pytest.approx(2.75)  # not (5 + 2) / 2
    assert compute("ctr", sums) == pytest.approx(0.625)
    assert compute("cpc", {"clicks": 0, "cost": 10.0}) is None


def test_pct_change_and_rounding() -> None:
    assert pct_change(150, 100) == 50.0
    assert pct_change(1, 3) == -66.7
    assert pct_change(5, 0) is None
    assert pct_change(None, 1) is None
    assert rounded("impressions", 1234.6) == 1235
    assert rounded("ecpm", 9.4567) == 9.46


def test_dod_and_wow_windows() -> None:
    end = date(2026, 11, 30)
    assert analytics.period_windows(end, "dod") == (
        date(2026, 11, 30),
        date(2026, 11, 30),
        date(2026, 11, 29),
        date(2026, 11, 29),
    )
    assert analytics.period_windows(end, "wow") == (
        date(2026, 11, 24),
        date(2026, 11, 30),
        date(2026, 11, 17),
        date(2026, 11, 23),
    )


def test_compare_periods_for_one_entity(tiny_conn) -> None:
    result = analytics.compare_periods(
        tiny_conn, "App / U1", "ecpm", "2026-11-30", "2026-11-30", "2026-11-29", "2026-11-29"
    )
    assert result["current"]["value"] == 2.0
    assert result["previous"]["value"] == 5.0
    assert result["change_pct"] == -60.0


def test_compare_periods_for_a_platform_total(sample_conn) -> None:
    result = analytics.compare_periods(
        sample_conn, "google_ads", "cost", "2026-11-24", "2026-11-30", "2026-11-17", "2026-11-23"
    )
    assert result["scope"] == "All google_ads entities"
    assert result["current"]["value"] > result["previous"]["value"]


def test_metric_must_belong_to_platform(tiny_conn) -> None:
    with pytest.raises(AnalyticsError, match="not tracked for google_ads"):
        analytics.compare_periods(
            tiny_conn,
            "Campaign C1",
            "ecpm",
            "2026-11-30",
            "2026-11-30",
            "2026-11-29",
            "2026-11-29",
        )


def test_resolve_entity_by_id_name_or_fragment(sample_conn) -> None:
    assert analytics.resolve_entity(sample_conn, "20000000002").name == "Generic - Puzzle Games"
    assert analytics.resolve_entity(sample_conn, "run tracker").name == "Run Tracker / Banner"
    with pytest.raises(AnalyticsError, match="ambiguous"):
        analytics.resolve_entity(sample_conn, "puzzle")
    with pytest.raises(AnalyticsError, match="unknown entity"):
        analytics.resolve_entity(sample_conn, "Nope")


def test_metric_trend(sample_conn) -> None:
    trend = analytics.get_metric_trend(sample_conn, "Run Tracker", "impressions", 14, "2026-11-30")
    assert len(trend["series"]) == 14
    assert trend["series"][-1] == {"date": "2026-11-30", "value": 0}
    assert trend["summary"]["latest"] == 0
    assert trend["summary"]["min"] == 0
    with pytest.raises(AnalyticsError):
        analytics.get_metric_trend(sample_conn, "Run Tracker", "impressions", 500, "2026-11-30")


def test_top_movers_ranks_by_absolute_change(sample_conn) -> None:
    result = analytics.top_movers(sample_conn, "cost", "2026-11-30", "dod", limit=3)
    movers = result["movers"]
    assert movers[0]["entity"] == "Generic - Puzzle Games"
    assert all(m["platform"] == "google_ads" for m in movers)
    changes = [abs(m["change_pct"]) for m in movers]
    assert changes == sorted(changes, reverse=True)
    with pytest.raises(AnalyticsError):
        analytics.top_movers(sample_conn, "likes", "2026-11-30")


def test_platform_kpis_cover_both_platforms(tiny_conn) -> None:
    kpis = {
        (k["platform"], k["metric"]): k for k in analytics.platform_kpis(tiny_conn, "2026-11-30")
    }
    assert kpis[("admob", "revenue")]["value"] == 6.0
    assert kpis[("admob", "revenue")]["dod_pct"] == 20.0
    assert kpis[("google_ads", "cpa")]["value"] == 15.0


def test_list_sources(sample_conn) -> None:
    sources = analytics.list_sources(sample_conn)
    assert len(sources["entities"]) == 6
    assert {f["platform"] for f in sources["files"]} == {"admob", "google_ads"}
    assert sources["units"]["ecpm"].startswith("USD")


def test_bad_dates_are_rejected() -> None:
    with pytest.raises(AnalyticsError):
        analytics.to_date("30/11/2026")
