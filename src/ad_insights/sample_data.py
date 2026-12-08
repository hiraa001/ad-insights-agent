"""Generate SYNTHETIC demo exports. None of this is real ad data.

Three fictional apps (one ad unit each) and three fictional search campaigns,
with weekly seasonality, light growth and noise, plus a few injected problems
so the detector and the agent have something to find:

* Puzzle Pop / Interstitial      eCPM falls by roughly 45% from the last 3 days
* Run Tracker / Banner           zero impressions on the last day
* Generic - Puzzle Games         CPC (and so spend) more than doubles on the last day
* Recipe Box / Rewarded video    impressions dip for 2 days, three weeks earlier
"""

from __future__ import annotations

import csv
import random
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path

ADMOB_FILE = "synthetic_admob_daily.csv"
GOOGLE_ADS_FILE = "synthetic_google_ads_daily.csv"


@dataclass(frozen=True)
class AdUnit:
    app: str
    unit: str
    unit_id: str
    impressions: float
    ctr: float  # fraction
    ecpm: float  # USD


@dataclass(frozen=True)
class Campaign:
    name: str
    campaign_id: str
    impressions: float
    ctr: float  # fraction
    cpc: float  # USD
    conv_rate: float  # conversions per click


AD_UNITS = (
    AdUnit(
        "Puzzle Pop", "Interstitial", "ca-app-pub-0000000000000000/1000000001", 42_000, 0.016, 9.50
    ),
    AdUnit(
        "Run Tracker", "Banner", "ca-app-pub-0000000000000000/1000000002", 120_000, 0.0045, 0.85
    ),
    AdUnit(
        "Recipe Box", "Rewarded video", "ca-app-pub-0000000000000000/1000000003", 9_000, 0.012, 18.0
    ),
)

CAMPAIGNS = (
    Campaign("Brand - Search", "20000000001", 6_000, 0.08, 0.35, 0.12),
    Campaign("Generic - Puzzle Games", "20000000002", 55_000, 0.022, 0.62, 0.04),
    Campaign("Competitor - Fitness Apps", "20000000003", 18_000, 0.015, 0.95, 0.05),
)


def _noise(rng: random.Random, sd: float) -> float:
    return max(0.5, rng.gauss(1.0, sd))


def generate(end: date = date(2026, 11, 30), days: int = 60, seed: int = 7):
    """Return (admob_rows, google_ads_rows) as lists of dicts ready for CSV writing."""
    rng = random.Random(seed)
    start = end - timedelta(days=days - 1)
    admob, ads = [], []
    for offset in range(days):
        day = start + timedelta(days=offset)
        growth = 1 + 0.002 * offset
        weekend = day.weekday() >= 5
        days_left = (end - day).days

        for u in AD_UNITS:
            imps = u.impressions * growth * (1.12 if weekend else 1.0) * _noise(rng, 0.05)
            ctr = u.ctr * _noise(rng, 0.05)
            ecpm = u.ecpm * _noise(rng, 0.04)
            if u.app == "Puzzle Pop" and days_left <= 2:
                ecpm *= 0.55  # demand / floor-price problem
            if u.app == "Run Tracker" and days_left == 0:
                imps = 0  # ad unit stopped serving
            if u.app == "Recipe Box" and days_left in (19, 20):
                imps *= 0.6  # an older, already-recovered fill dip
            imps_i = round(imps)
            clicks = round(imps_i * ctr)
            revenue = round(imps_i * ecpm / 1000, 2)
            admob.append(
                {
                    "Date": day.isoformat(),
                    "App": u.app,
                    "Ad unit": u.unit,
                    "Ad unit ID": u.unit_id,
                    "Impressions": imps_i,
                    "Clicks": clicks,
                    "Estimated earnings (USD)": f"{revenue:.2f}",
                    "Observed eCPM (USD)": f"{(1000 * revenue / imps_i) if imps_i else 0:.2f}",
                }
            )

        for c in CAMPAIGNS:
            imps = c.impressions * growth * (0.9 if weekend else 1.0) * _noise(rng, 0.05)
            ctr = c.ctr * _noise(rng, 0.04)
            cpc = c.cpc * _noise(rng, 0.04)
            conv_rate = c.conv_rate * _noise(rng, 0.03)
            if c.name.startswith("Generic") and days_left == 0:
                cpc *= 2.3  # bid strategy / auction pressure spike
            imps_i = round(imps)
            clicks = round(imps_i * ctr)
            ads.append(
                {
                    "Day": day.isoformat(),
                    "Campaign": c.name,
                    "Campaign ID": c.campaign_id,
                    "Currency code": "USD",
                    "Impr.": f"{imps_i:,}",
                    "Clicks": f"{clicks:,}",
                    "Cost": f"{clicks * cpc:,.2f}",
                    "Conversions": f"{clicks * conv_rate:.2f}",
                }
            )
    return admob, ads


def write_sample(out_dir: str | Path, end: date = date(2026, 11, 30), days: int = 60) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    admob, ads = generate(end=end, days=days)
    start = end - timedelta(days=days - 1)

    admob_path = out / ADMOB_FILE
    with admob_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(admob[0]))
        writer.writeheader()
        writer.writerows(admob)

    ads_path = out / GOOGLE_ADS_FILE
    with ads_path.open("w", newline="", encoding="utf-8") as f:
        # Google Ads report downloads start with a title and a date-range line.
        f.write("Campaign report (SYNTHETIC DEMO DATA)\n")
        f.write(f'"{start:%B} {start.day}, {start.year} - {end:%B} {end.day}, {end.year}"\n')
        writer = csv.DictWriter(f, fieldnames=list(ads[0]))
        writer.writeheader()
        writer.writerows(ads)
        f.write("Total: Account,,,USD,,,,\n")
    return [admob_path, ads_path]
