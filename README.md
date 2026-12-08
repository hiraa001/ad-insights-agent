# ad-insights-agent

**A Claude agent that reads your AdMob and Google Ads daily exports and writes the morning report: what broke, the numbers that show it, what might have caused it, and what to do next.**

[![CI](https://github.com/hiraa001/ad-insights-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/hiraa001/ad-insights-agent/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

![Daily report produced in demo mode from synthetic data](docs/demo.png)

*The screenshot is from **demo mode** on **synthetic data**: no API call was made and none of these numbers are real.*

## Why

Anyone running apps with ads checks the same things every morning. Did revenue drop? Did an ad unit stop serving? Did a campaign's spend suddenly jump? The data sits in two dashboards with different exports, and a problem that starts on Friday evening can go unnoticed until Monday.

Asking a language model to "look at the data" is risky. Models are good at explaining and prioritising, but they can invent numbers. This project splits the work:

- **Plain Python does the maths.** Loading, aggregating, period comparisons and anomaly detection are deterministic and unit-tested.
- **Claude does the reasoning.** It decides what to look at, calls the tools, links related signals (spend up *because* CPC is up) and writes the report.
- **A check sits between them.** The model may only quote numbers that tools returned. After every run, a grounding check confirms that every number in the report appears in a tool result.

## Features

- **Ingest** AdMob-style and Google Ads-style CSV exports into SQLite. The format is detected from the header row, title lines and `Total` rows are skipped, and `1,234.50` and `--` values are handled. Re-importing a file updates rows instead of duplicating them.
- **Metabase-ready schema**: `entities`, `daily_metrics`, `ingest_runs` and a `v_daily_metrics` view that adds CTR, eCPM, CPC and CPA.
- **Deterministic analytics**: day-over-day and week-over-week changes, trends, period comparisons and top movers. Ratios are always computed from totals, never by averaging daily ratios.
- **Anomaly detection**: a rolling 14-day median baseline with a robust (MAD) z-score and a minimum % change. It flags revenue, eCPM and CTR drops, spend, CPC and CPA spikes, and ad units that serve zero impressions.
- **Tool-using agent** built on the Anthropic Python SDK, with six tools and a manual agent loop small enough to read in one sitting.
- **Grounding check**: every number in the report is matched against the numbers in tool results. `--strict` fails the run if any number cannot be traced.
- **Reports** in Markdown and self-contained HTML (inline CSS and SVG sparklines, no external assets), plus a JSON log of every tool call.
- **Offline demo mode** that runs the whole pipeline without an API key.

## Architecture

```mermaid
flowchart LR
    A[AdMob CSV] --> I[ingest.py<br/>detect format, upsert]
    G[Google Ads CSV] --> I
    I --> DB[(SQLite<br/>entities, daily_metrics,<br/>v_daily_metrics)]
    DB --> M[Metabase<br/>dashboards]
    DB --> AN[analytics.py<br/>anomalies.py]
    AN --> T[tools.py<br/>6 tools, JSON results]
    T <-->|tool_use / tool_result| L[agent.py<br/>agent loop]
    L <-->|Messages API| C[Claude<br/>or DemoClient]
    L --> GR[grounding.py<br/>number check]
    GR --> R[report.py<br/>Markdown + HTML]
    DB -->|KPIs, sparklines| R
```

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/hiraa001/ad-insights-agent.git
cd ad-insights-agent
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
```

### 1. Demo mode (no API key)

```bash
ad-insights ingest "data/sample/*.csv"
ad-insights analyze --date 2026-11-30 --demo
```

Open `reports/report-2026-11-30.html`.

> **What demo mode is:** `--demo` swaps Claude for `DemoClient`, a scripted stand-in with the same `messages.create` interface. It makes the tool calls a live run typically makes (sources and anomalies first, then a trend and a period comparison for each problem) and fills report templates from the tool results. The tools, agent loop, grounding check and report rendering are all real. Only the reasoning and the wording are scripted. It shows the pipeline, not Claude's judgement.

> **What the sample data is:** `data/sample/synthetic_*.csv` is **synthetic**. It has three fictional apps and three fictional campaigns over 60 days, with noise and a few planted problems. Regenerate it with `ad-insights sample`.

To see only the rule-based detector, without any agent:

```bash
ad-insights anomalies --date 2026-11-30
```

### 2. With Claude

```bash
cp .env.example .env               # then set ANTHROPIC_API_KEY
ad-insights analyze --date 2026-11-30
```

| Setting | Where | Default |
|---|---|---|
| API key | `ANTHROPIC_API_KEY` | required for live runs |
| Model | `ANTHROPIC_MODEL` or `--model` | `claude-sonnet-5-5` |
| Database | `AD_INSIGHTS_DB` or `--db` | `data/ad_insights.db` |
| Anomaly look-back | `--since` | report date minus 6 days |
| Fail on untraced numbers | `--strict` | off |

### Using your own exports

AdMob-style header (extra columns are ignored):

```
Date,App,Ad unit,Ad unit ID,Impressions,Clicks,Estimated earnings (USD)
```

Google Ads-style header (title and date-range lines above it are skipped):

```
Day,Campaign,Campaign ID,Currency code,Impr.,Clicks,Cost,Conversions
```

## Example report excerpt

From the demo run on synthetic data:

> **Headline:** Spend spike on Generic - Puzzle Games is the most urgent issue on 2026-11-30. AdMob revenue for the last 7 days is $4,652.28 (-11.8% week over week). Google Ads spend is $9,867.01 (+12.6% week over week).
>
> **[CRITICAL] Run Tracker / Banner served no impressions**
> Impressions 0 on 2026-11-30 vs 14-day median 135,148 (-100.0%). 14-day range 0 to 165,174, mean 130,178.
>
> **Likely cause (hypothesis):** going from a median of 135,148 impressions to none in one day is consistent with the app no longer requesting ads: a release that broke the ad SDK call, a paused or deleted ad unit, or a policy restriction.
>
> **Action:** Today: check Run Tracker / Banner in AdMob for a disabled unit or policy issue, then test an ad request on the latest app build.
>
> **Grounding check:** All 48 numbers in the agent's text were found in tool results.

The KPI strip in the same report shows blended AdMob eCPM **up** 167.6% day over day while one unit's eCPM fell. Nothing is wrong with the maths. The banner, the cheapest inventory, served nothing, so the blend shifted towards the expensive units. This mix effect is why the agent works per entity, not only on totals.

## How it works

### The tools

| Tool | What it returns |
|---|---|
| `list_sources` | Imported files, every ad unit and campaign, their metrics, date ranges and units |
| `find_anomalies(since)` | Detector episodes from `since` to the report date: latest value, baseline median, % change, robust z |
| `get_metric_trend(entity, metric, days)` | Daily series plus min, max, mean, latest and change vs the first day |
| `compare_periods(entity, metric, ...)` | One metric over two date ranges, for an entity or a whole platform |
| `top_movers(metric, period)` | Entities ranked by the size of their DoD or WoW change |
| `submit_report(headline, anomalies, likely_causes, actions)` | How the agent hands in its findings, as structured data |

Each tool wraps a function in `analytics.py` or `anomalies.py` and returns JSON. Values leave the analytics layer already rounded (money to 2 decimals, % changes to 1), so the model can copy them as they are.

### The agent loop

`agent.py` implements the Messages API tool-use contract directly:

```python
while True:
    response = client.messages.create(
        model=model, max_tokens=16_000, system=SYSTEM_PROMPT, tools=TOOLS, messages=messages
    )
    messages.append({"role": "assistant", "content": response.content})
    if response.stop_reason != "tool_use":
        break
    results = [run_each_tool_use_block(...)]  # errors go back with is_error=True
    messages.append({"role": "user", "content": results})  # all results in ONE user turn
```

- Every `tool_use` block gets a `tool_result` with the same `tool_use_id`, and all results for a turn go back in a single user message.
- Bad tool input (an unknown entity, a metric a platform does not track) comes back to the model as an error result it can recover from, not as a crash.
- The loop stops on a turn limit, treats `refusal` and `max_tokens` as errors, and requires a `submit_report` call.
- No `temperature`, `tool_choice` or assistant prefill is sent, since current models reject them.
- The client is injected, so tests and demo mode use the same loop. `tests/test_sdk_wire.py` also runs the loop through the real `anthropic` SDK against a mocked HTTP transport, to check the request and response shapes.

### Keeping numbers honest

The system prompt says: *only state numbers that appear in tool results; never calculate a number yourself; causes are hypotheses.* `grounding.py` then checks the result. It pulls every number out of the report text (dates and ids are skipped) and matches each one, at the precision it was written, against every number in the tool inputs and outputs. "$2,085.37", "+170.6%" and "about 171%" all match. "Revenue fell 3x" does not. The result is printed, shown in the report, and with `--strict` it sets the exit code.

The KPI strip and the sparklines in the HTML report come straight from the database, not from the model.

## Using with Metabase

The SQLite file is ready to query. Metabase includes a SQLite driver.

```bash
docker run -d -p 3000:3000 -v "$PWD/data:/data" --name metabase metabase/metabase
```

1. Open http://localhost:3000 and finish the setup.
2. Go to **Admin → Databases → Add database → SQLite**, and set the filename to `/data/ad_insights.db`.
3. Build questions on the `v_daily_metrics` view. Useful starting points:
   - revenue by `entity_name` per `date` (line chart, AdMob)
   - `cost` and `cpa` per campaign per `date` (Google Ads)
   - a table of today's rows sorted by `ctr_pct`

```sql
-- Weekly eCPM per ad unit, computed from totals
SELECT entity_name,
       strftime('%Y-%W', date)                    AS week,
       ROUND(1000.0 * SUM(revenue) / SUM(impressions), 2) AS ecpm
FROM v_daily_metrics
WHERE platform = 'admob'
GROUP BY entity_name, week
ORDER BY week, entity_name;
```

For a shared team setup, load the same schema into Postgres. The SQL in `db.py` is plain.

## Project structure

```
ad-insights-agent/
├── src/ad_insights/
│   ├── cli.py           # ad-insights ingest | analyze | anomalies | sample
│   ├── db.py            # SQLite schema and the v_daily_metrics view
│   ├── ingest.py        # CSV format detection, parsing, upsert
│   ├── metrics.py       # metric definitions, ratios from sums, rounding
│   ├── analytics.py     # trends, period comparisons, DoD/WoW, top movers
│   ├── anomalies.py     # rolling median + MAD detector, episode grouping
│   ├── tools.py         # tool schemas for the API and the dispatcher
│   ├── agent.py         # system prompt and the agent loop
│   ├── grounding.py     # "every number came from a tool" check
│   ├── report.py        # Markdown and HTML rendering
│   ├── fake_client.py   # ReplayClient (tests) and DemoClient (--demo)
│   └── sample_data.py   # synthetic data generator
├── tests/               # pytest, no network or API key needed
├── data/sample/         # synthetic_admob_daily.csv, synthetic_google_ads_daily.csv
├── docs/demo.png
└── .github/workflows/ci.yml
```

## Tests

```bash
pytest          # 65 tests, about 10 seconds, no network
ruff check . && ruff format --check .
```

The tests cover CSV parsing and idempotent upserts, ratio maths, DoD/WoW windows, the detector (it finds the planted problems, has no false positives in a quiet period, and handles flat histories and short histories), tool dispatch and error results, the agent loop (message shapes, `tool_use_id` matching, turn limits, refusals, missing reports, invented numbers caught by grounding), report rendering (sections, labels, HTML escaping), the CLI, and one run through the real SDK over a mocked transport. CI runs lint, the tests and a demo run on Python 3.11 and 3.12.

## Roadmap

- Pull data straight from the AdMob and Google Ads reporting APIs instead of CSV exports.
- Seasonality-aware baselines (same weekday last weeks) for apps with strong weekly cycles.
- Ad-source and country breakdowns, so the agent can test "which demand partner dropped?" itself.
- A scheduled run that posts the report to Slack or email.
- An evaluation set of past incidents to measure how often the agent's top issue is the right one.

## License

[MIT](LICENSE) © 2026 Hira Tanveer
