"""Metric definitions shared by analytics, anomaly detection and the tools.

Additive metrics (impressions, clicks, revenue, cost, conversions) are summed.
Ratio metrics (CTR, eCPM, CPC, CPA) are always recomputed from the sums, so a
7-day eCPM is total revenue / total impressions, not an average of daily eCPMs.
"""

from __future__ import annotations

from collections.abc import Mapping

ADDITIVE = ("impressions", "clicks", "revenue", "cost", "conversions")

PLATFORM_METRICS: dict[str, tuple[str, ...]] = {
    "admob": ("impressions", "clicks", "ctr", "revenue", "ecpm"),
    "google_ads": ("impressions", "clicks", "ctr", "cost", "cpc", "conversions", "cpa"),
}

ALL_METRICS: tuple[str, ...] = tuple(
    dict.fromkeys(m for metrics in PLATFORM_METRICS.values() for m in metrics)
)

UNITS: dict[str, str] = {
    "impressions": "count",
    "clicks": "count",
    "ctr": "percent",
    "revenue": "USD",
    "ecpm": "USD per 1,000 impressions",
    "cost": "USD",
    "cpc": "USD per click",
    "conversions": "count",
    "cpa": "USD per conversion",
}

LABELS: dict[str, str] = {
    "impressions": "Impressions",
    "clicks": "Clicks",
    "ctr": "CTR",
    "revenue": "Revenue",
    "ecpm": "eCPM",
    "cost": "Spend",
    "cpc": "CPC",
    "conversions": "Conversions",
    "cpa": "CPA",
}

# Decimal places used everywhere a value leaves the analytics layer. Tools and the
# report use the same rounding, which is what makes the grounding check possible.
DECIMALS: dict[str, int] = {
    "impressions": 0,
    "clicks": 0,
    "ctr": 2,
    "revenue": 2,
    "ecpm": 2,
    "cost": 2,
    "cpc": 2,
    "conversions": 1,
    "cpa": 2,
}


def metrics_for(platform: str) -> tuple[str, ...]:
    return PLATFORM_METRICS[platform]


def compute(metric: str, sums: Mapping[str, float | None]) -> float | None:
    """Compute a metric from summed additive columns. Returns None if undefined."""
    if metric in ADDITIVE:
        return sums.get(metric)
    imps = sums.get("impressions") or 0
    clicks = sums.get("clicks") or 0
    if metric == "ctr":
        return 100.0 * clicks / imps if imps else None
    if metric == "ecpm":
        revenue = sums.get("revenue")
        return 1000.0 * revenue / imps if imps and revenue is not None else None
    if metric == "cpc":
        cost = sums.get("cost")
        return cost / clicks if clicks and cost is not None else None
    if metric == "cpa":
        cost, conv = sums.get("cost"), sums.get("conversions")
        return cost / conv if conv and cost is not None else None
    raise ValueError(f"unknown metric: {metric}")


def rounded(metric: str, value: float | None) -> float | int | None:
    if value is None:
        return None
    places = DECIMALS[metric]
    return round(value) if places == 0 else round(value, places)


def pct_change(current: float | None, previous: float | None) -> float | None:
    """Percentage change rounded to one decimal, or None when it is undefined."""
    if current is None or previous is None or previous == 0:
        return None
    return round(100.0 * (current - previous) / abs(previous), 1)
