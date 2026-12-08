from __future__ import annotations

from datetime import date, timedelta

import pytest

from ad_insights.anomalies import detect_anomalies, group_episodes, robust_score
from ad_insights.db import connect
from ad_insights.ingest import store_rows

from .conftest import admob_row


def _flat_history(days: int = 14, revenue: float = 10.0, imps: int = 1000):
    start = date(2026, 11, 1)
    return [
        admob_row((start + timedelta(days=i)).isoformat(), imps, 10, revenue) for i in range(days)
    ]


def test_robust_score() -> None:
    base, change, z = robust_score(50.0, [10, 11, 9, 10, 10, 12, 8])
    assert base == 10
    assert change == pytest.approx(400.0)
    assert z is not None and z > 10


def test_injected_anomalies_are_found_on_report_date(sample_conn) -> None:
    found = detect_anomalies(sample_conn, "2026-11-30", "2026-11-30")
    flagged = {(a.entity, a.metric, a.kind) for a in found}
    assert ("Run Tracker / Banner", "impressions", "zero_impressions") in flagged
    assert ("Generic - Puzzle Games", "cost", "spike") in flagged
    assert ("Generic - Puzzle Games", "cpc", "spike") in flagged
    assert ("Puzzle Pop / Interstitial", "ecpm", "drop") in flagged
    # Nothing else: the other entities were not touched.
    assert {a.entity for a in found} == {
        "Run Tracker / Banner",
        "Generic - Puzzle Games",
        "Puzzle Pop / Interstitial",
    }


def test_zero_impressions_is_critical(sample_conn) -> None:
    [zero] = [
        a
        for a in detect_anomalies(sample_conn, "2026-11-30", "2026-11-30")
        if a.kind == "zero_impressions"
    ]
    assert zero.severity == "critical"
    assert zero.value == 0
    assert zero.change_pct == -100.0


def test_older_dip_is_found_only_in_its_window(sample_conn) -> None:
    older = detect_anomalies(sample_conn, "2026-11-05", "2026-11-15")
    assert {a.entity for a in older} == {"Recipe Box / Rewarded video"}
    assert {a.date for a in older} == {"2026-11-10", "2026-11-11"}


def test_no_false_positives_in_a_quiet_period(sample_conn) -> None:
    assert detect_anomalies(sample_conn, "2026-10-20", "2026-11-05") == []


def test_flat_history_uses_the_percentage_rule() -> None:
    conn = connect(":memory:")
    rows = _flat_history()
    rows.append(admob_row("2026-11-15", 1000, 10, 7.0))  # revenue -30%, MAD is zero
    store_rows(conn, rows)
    [a] = [a for a in detect_anomalies(conn, "2026-11-15", "2026-11-15") if a.metric == "revenue"]
    assert a.robust_z is None
    assert a.change_pct == -30.0
    assert a.severity == "warning"


def test_small_moves_are_ignored() -> None:
    conn = connect(":memory:")
    store_rows(conn, [*_flat_history(), admob_row("2026-11-15", 1000, 10, 9.0)])  # -10%
    assert detect_anomalies(conn, "2026-11-15", "2026-11-15") == []


def test_needs_enough_history() -> None:
    conn = connect(":memory:")
    store_rows(conn, [*_flat_history(days=3), admob_row("2026-11-04", 0, 0, 0.0)])
    assert detect_anomalies(conn, "2026-11-04", "2026-11-04") == []


def test_episodes_merge_consecutive_days(sample_conn) -> None:
    episodes = group_episodes(detect_anomalies(sample_conn, "2026-11-24", "2026-11-30"))
    ecpm = next(e for e in episodes if e["metric"] == "ecpm")
    assert (ecpm["first_date"], ecpm["last_date"], ecpm["days_flagged"]) == (
        "2026-11-28",
        "2026-11-30",
        3,
    )
    assert episodes[0]["severity"] == "critical"  # most severe first
