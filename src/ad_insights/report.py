"""Render the agent's report as Markdown and as a self-contained HTML page.

The headline, anomalies, causes and actions come from the agent. The KPI strip
and the sparklines are computed directly from the database, so they do not
depend on the model at all.
"""

from __future__ import annotations

import html
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from . import __version__
from .agent import AgentResult, ToolCall
from .analytics import AnalyticsError, daily_series, platform_kpis, resolve_entity, to_date
from .grounding import Grounding
from .metrics import LABELS, rounded

PLATFORM_LABELS = {"admob": "AdMob", "google_ads": "Google Ads"}
# Direction that counts as good news, for colouring changes. Spend is neutral.
GOOD_WHEN_UP = {"impressions", "clicks", "ctr", "revenue", "ecpm", "conversions"}
GOOD_WHEN_DOWN = {"cpc", "cpa"}
KPI_METRICS = {
    "admob": ("revenue", "ecpm", "impressions", "ctr"),
    "google_ads": ("cost", "conversions", "cpa", "cpc"),
}
METRIC_BY_NAME = {
    **{k: k for k in LABELS},
    **{v.lower(): k for k, v in LABELS.items()},
    "spend": "cost",
    "earnings": "revenue",
}


@dataclass
class ReportBundle:
    report_date: str
    mode: str  # "demo" or "live"
    model: str
    report: dict[str, Any]
    kpis: list[dict[str, Any]]
    grounding: Grounding
    tool_calls: list[ToolCall]
    sparklines: list[list[tuple[str, float | None]] | None] = field(default_factory=list)
    synthetic_data: bool = False
    generated_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M"))


def build_bundle(
    conn: sqlite3.Connection, result: AgentResult, report_date: str, mode: str
) -> ReportBundle:
    sparks = [
        _sparkline_series(conn, a.get("entity", ""), a.get("metric", ""), report_date)
        for a in result.report.get("anomalies", [])
    ]
    synthetic = bool(
        conn.execute(
            "SELECT 1 FROM ingest_runs WHERE lower(file_name) LIKE '%synthetic%' LIMIT 1"
        ).fetchone()
    )
    return ReportBundle(
        report_date=report_date,
        mode=mode,
        model=result.model,
        report=result.report,
        kpis=platform_kpis(conn, report_date),
        grounding=result.grounding,
        tool_calls=result.tool_calls,
        sparklines=sparks,
        synthetic_data=synthetic,
    )


def _sparkline_series(
    conn: sqlite3.Connection, entity_ref: str, metric_name: str, report_date: str, days: int = 14
) -> list[tuple[str, float | None]] | None:
    metric = METRIC_BY_NAME.get(metric_name.strip().lower())
    if not metric:
        return None
    try:
        entity = resolve_entity(conn, entity_ref)
    except AnalyticsError:
        return None
    end = to_date(report_date)
    series = daily_series(conn, entity.entity_id, metric, end - timedelta(days=days - 1), end)
    return [(d, rounded(metric, v)) for d, v in series] or None


# --------------------------------------------------------------------------- helpers


def fmt_value(metric: str, value: float | None) -> str:
    if value is None:
        return "n/a"
    if metric in ("revenue", "cost", "ecpm", "cpc", "cpa"):
        return f"${value:,.2f}"
    if metric == "ctr":
        return f"{value:.2f}%"
    if metric == "conversions":
        return f"{value:,.1f}"
    return f"{int(value):,}"


def fmt_pct(pct: float | None) -> str:
    return "n/a" if pct is None else f"{pct:+.1f}%"


def tone(metric: str, pct: float | None) -> str:
    if pct is None or abs(pct) < 0.05:
        return "flat"
    up = pct > 0
    if metric in GOOD_WHEN_UP:
        return "good" if up else "bad"
    if metric in GOOD_WHEN_DOWN:
        return "bad" if up else "good"
    return "flat"


def _mode_line(b: ReportBundle) -> str:
    if b.mode == "demo":
        line = "Demo mode: a scripted stand-in for Claude made the tool calls and filled the text."
    else:
        line = f"Written by {b.model} using tool calls only."
    if b.synthetic_data:
        line += " Data: SYNTHETIC demo data, not real ad performance."
    return line


def _grounding_line(g: Grounding) -> str:
    if g.ok:
        return f"All {g.checked} numbers in the agent's text were found in tool results."
    missing = ", ".join(g.unmatched)
    return (
        f"{len(g.unmatched)} of {g.checked} numbers were not found in tool results: "
        f"{missing}. Treat them with care."
    )


def _call_line(call: ToolCall) -> str:
    args = (
        ", ".join(f"{k}={v!r}" for k, v in call.input.items())
        if call.name != "submit_report"
        else "..."
    )
    return f"{call.name}({args})" + ("  -> error" if call.is_error else "")


# --------------------------------------------------------------------------- markdown


def render_markdown(b: ReportBundle) -> str:
    r = b.report
    out = [f"# Daily ad performance report: {b.report_date}", "", f"> {_mode_line(b)}", ""]
    out += ["## Headline", "", r["headline"], ""]

    out += [
        "## Key numbers",
        "",
        "| Platform | Metric | Value on the day | Day over day | Week over week (7 days) |",
        "|---|---|---:|---:|---:|",
    ]
    for k in b.kpis:
        if k["metric"] in KPI_METRICS[k["platform"]]:
            out.append(
                f"| {PLATFORM_LABELS[k['platform']]} | {LABELS[k['metric']]} | "
                f"{fmt_value(k['metric'], k['value'])} | {fmt_pct(k['dod_pct'])} | "
                f"{fmt_pct(k['wow_pct'])} |"
            )
    out.append("")

    out += ["## Anomalies", ""]
    if not r["anomalies"]:
        out += ["No anomalies were flagged.", ""]
    for i, a in enumerate(r["anomalies"], 1):
        out += [
            f"### {i}. [{a['severity'].upper()}] {a['title']}",
            "",
            f"*{a['entity']} · {a['metric']}*",
            "",
            a["evidence"],
            "",
        ]

    out += ["## Likely causes (hypotheses, not confirmed)", ""]
    out += [f"- {c}" for c in r["likely_causes"]] or ["- None."]
    out += ["", "## Recommended actions", ""]
    out += [f"{i}. {a}" for i, a in enumerate(r["actions"], 1)] or ["1. None."]
    out += ["", "## Grounding check", "", _grounding_line(b.grounding), ""]
    out += ["## Tool calls", ""]
    out += [f"{i}. `{_call_line(c)}`" for i, c in enumerate(b.tool_calls, 1)]
    out += ["", f"<sub>ad-insights-agent {__version__} · generated {b.generated_at}</sub>", ""]
    return "\n".join(out)


# --------------------------------------------------------------------------- html

CSS = """
:root{--bg:#f5f6f8;--card:#fff;--ink:#16191f;--muted:#5d6675;--line:#e2e5ea;--accent:#2f4fd8;
--crit:#c4282b;--crit-bg:#fdecec;--warn:#a65800;--warn-bg:#fff3e2;--info:#2f4fd8;--info-bg:#eef1fd;
--good:#1f7a3a;--bad:#c4282b;--flat:#5d6675;--spark:#8a94a6}
@media (prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#111318;--card:#1a1d24;
--ink:#e8eaee;--muted:#9aa3b2;--line:#2b303a;--accent:#8ea2ff;--crit:#ff8a8a;--crit-bg:#3a1d1f;
--warn:#ffb866;--warn-bg:#3a2a14;--info:#8ea2ff;--info-bg:#1f2540;--good:#6fd08c;--bad:#ff8a8a;
--flat:#9aa3b2;--spark:#6b7385}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,"Segoe UI",
Roboto,"Helvetica Neue",Arial,sans-serif}
.wrap{max-width:1040px;margin:0 auto;padding:32px 16px 48px}
header{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap;
margin-bottom:20px}
h1{font-size:26px;line-height:1.2;margin:0 0 4px;letter-spacing:-.01em}
.date{font-size:15px;font-weight:600;margin-bottom:2px}
.sub{color:var(--muted);font-size:13px;max-width:640px}
.badges{display:flex;gap:8px;flex-wrap:wrap}
.badge{font-size:12px;font-weight:600;padding:4px 10px;border-radius:999px;
border:1px solid var(--line);background:var(--card);color:var(--muted)}
.badge.demo{color:var(--warn);background:var(--warn-bg);border-color:transparent}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:20px 22px;
margin-bottom:16px}
h2{font-size:13px;text-transform:uppercase;letter-spacing:.06em;color:var(--muted);margin:0 0 12px}
.headline{font-size:17px;line-height:1.6;margin:0}
.kpis{display:grid;grid-template-columns:repeat(2,1fr);gap:16px}
.kpis .card{margin-bottom:0}
.nw{white-space:nowrap}
.legend{font-size:12px;color:var(--muted);margin:8px 2px 16px}
.note{text-transform:none;letter-spacing:0;font-weight:400;margin-left:8px;font-size:12px}
.kpi-group h2{margin-bottom:10px}
.kpi-row{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
.kpi{border:1px solid var(--line);border-radius:10px;padding:10px 12px}
.kpi .label{font-size:12px;color:var(--muted)}
.kpi .value{font-size:20px;font-weight:650;margin:2px 0;font-variant-numeric:tabular-nums}
.kpi .delta{font-size:12px;font-variant-numeric:tabular-nums;color:var(--muted)}
.good{color:var(--good)}.bad{color:var(--bad)}.flat{color:var(--flat)}
.anomaly{display:grid;grid-template-columns:1fr 240px;gap:20px;padding:16px 0;
border-top:1px solid var(--line)}
.anomaly:first-of-type{border-top:0;padding-top:4px}
.anomaly h3{font-size:16px;margin:0 0 2px;display:flex;align-items:center;gap:8px;flex-wrap:wrap}
.sev{font-size:11px;font-weight:700;letter-spacing:.05em;text-transform:uppercase;padding:2px 8px;
border-radius:6px}
.sev.critical{color:var(--crit);background:var(--crit-bg)}
.sev.warning{color:var(--warn);background:var(--warn-bg)}
.sev.info{color:var(--info);background:var(--info-bg)}
.meta{font-size:13px;color:var(--muted);margin-bottom:6px}
.evidence{margin:0;font-variant-numeric:tabular-nums}
.spark{align-self:center}
.spark svg{display:block;width:100%;height:56px}
.spark .cap{font-size:11px;color:var(--muted);display:flex;justify-content:space-between}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:16px}
ul,ol{margin:0;padding-left:20px}
li{margin:0 0 8px}
.hyp{font-size:11px;font-weight:600;color:var(--muted);border:1px solid var(--line);
border-radius:6px;padding:1px 6px;margin-left:6px;vertical-align:1px}
.ground{display:flex;gap:10px;align-items:flex-start}
.ground .dot{width:10px;height:10px;border-radius:50%;margin-top:7px;flex:none}
.ground.ok .dot{background:var(--good)}.ground.no .dot{background:var(--warn)}
details{font-size:13px;color:var(--muted)}
summary{cursor:pointer}
code{font:12px/1.5 ui-monospace,SFMono-Regular,Consolas,monospace}
footer{font-size:12px;color:var(--muted);margin-top:8px}
@media (max-width:760px){.kpis,.cols{grid-template-columns:1fr}
.kpi-row{grid-template-columns:repeat(2,1fr)}.anomaly{grid-template-columns:1fr}}
"""


def _sentences(text: str) -> str:
    """Escape evidence text and put each sentence on its own line."""
    parts = re.split(r"(?<!e\.g\.)(?<!i\.e\.)(?<=\.)\s+(?=\S)", text.strip())
    lines = (
        re.sub(r"(\d{4}-\d{2}-\d{2})", r'<span class="nw">\1</span>', html.escape(p)) for p in parts
    )
    return "<br>".join(lines)


def _svg_sparkline(series: list[tuple[str, float | None]], severity: str) -> str:
    points = [(i, v) for i, (_, v) in enumerate(series) if v is not None]
    if len(points) < 2:
        return ""
    w, h, pad = 240, 56, 4
    lo = min(v for _, v in points)
    hi = max(v for _, v in points)
    span = (hi - lo) or 1.0
    n = len(series) - 1 or 1

    def xy(i: int, v: float) -> tuple[float, float]:
        return pad + i * (w - 2 * pad) / n, h - pad - (v - lo) * (h - 2 * pad) / span

    coords = [xy(i, v) for i, v in points]
    line = " ".join(f"{x:.1f},{y:.1f}" for x, y in coords)
    area = f"{coords[0][0]:.1f},{h - pad} {line} {coords[-1][0]:.1f},{h - pad}"
    lx, ly = coords[-1]
    color = {"critical": "var(--crit)", "warning": "var(--warn)"}.get(severity, "var(--info)")
    return (
        f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" '
        f'aria-label="14-day trend">'
        f'<polygon points="{area}" fill="var(--spark)" opacity=".12"/>'
        f'<polyline points="{line}" fill="none" stroke="var(--spark)" stroke-width="1.6" '
        f'vector-effect="non-scaling-stroke" stroke-linejoin="round"/>'
        f'<circle cx="{lx:.1f}" cy="{ly:.1f}" r="3.5" fill="{color}"/></svg>'
    )


def render_html(b: ReportBundle) -> str:
    e = html.escape
    r = b.report
    badges = []
    if b.mode == "demo":
        badges.append('<span class="badge demo">Demo mode · scripted agent</span>')
    else:
        badges.append(f'<span class="badge">Model: {e(b.model)}</span>')
    if b.synthetic_data:
        badges.append('<span class="badge demo">Synthetic data</span>')
    badges.append(f'<span class="badge">{len(b.tool_calls)} tool calls</span>')

    kpi_html = []
    by_key = {(k["platform"], k["metric"]): k for k in b.kpis}
    for platform, metrics in KPI_METRICS.items():
        cells = []
        for m in metrics:
            k = by_key.get((platform, m))
            if not k:
                continue
            cells.append(
                f'<div class="kpi"><div class="label">{e(LABELS[m])}</div>'
                f'<div class="value">{e(fmt_value(m, k["value"]))}</div>'
                f'<div class="delta"><span class="{tone(m, k["dod_pct"])}">'
                f"{e(fmt_pct(k['dod_pct']))}</span> DoD</div>"
                f'<div class="delta"><span class="{tone(m, k["wow_pct"])}">'
                f"{e(fmt_pct(k['wow_pct']))}</span> WoW</div></div>"
            )
        if cells:
            scope = "all ad units" if platform == "admob" else "all campaigns"
            kpi_html.append(
                f'<section class="card kpi-group"><h2>{PLATFORM_LABELS[platform]}'
                f'<span class="note">{scope}</span></h2>'
                f'<div class="kpi-row">{"".join(cells)}</div></section>'
            )

    anomalies = []
    for i, a in enumerate(r["anomalies"]):
        sev = a.get("severity", "info")
        series = b.sparklines[i] if i < len(b.sparklines) else None
        spark = ""
        if series:
            svg = _svg_sparkline(series, sev)
            if svg:
                spark = (
                    f'<div class="spark">{svg}<div class="cap"><span>{e(series[0][0])}'
                    f"</span><span>{e(series[-1][0])}</span></div></div>"
                )
        anomalies.append(
            f'<div class="anomaly"><div><h3><span class="sev {e(sev)}">{e(sev)}</span>'
            f'{e(a["title"])}</h3><div class="meta">{e(a["entity"])} · {e(a["metric"])}</div>'
            f'<p class="evidence">{_sentences(a["evidence"])}</p></div>{spark}</div>'
        )
    if not anomalies:
        anomalies.append('<p class="evidence">No anomalies were flagged.</p>')

    causes = "".join(f"<li>{e(c)}</li>" for c in r["likely_causes"]) or "<li>None.</li>"
    actions = "".join(f"<li>{e(a)}</li>" for a in r["actions"]) or "<li>None.</li>"
    calls = "".join(f"<li><code>{e(_call_line(c))}</code></li>" for c in b.tool_calls)
    g = b.grounding
    nice_date = to_date(b.report_date).strftime("%A %d %B %Y").replace(" 0", " ")

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Ad report {e(b.report_date)}</title><style>{CSS}</style></head>
<body><div class="wrap">
<header><div><h1>Daily ad performance</h1><div class="date">{e(nice_date)}</div>
<div class="sub">{e(_mode_line(b))}</div></div><div class="badges">{"".join(badges)}</div></header>
<section class="card"><h2>Headline</h2><p class="headline">{e(r["headline"])}</p></section>
<div class="kpis">{"".join(kpi_html)}</div>
<p class="legend">Values are for {e(b.report_date)}. DoD compares with the day before; WoW compares
the last 7 days with the 7 days before. CTR, eCPM, CPC and CPA are computed from totals.</p>
<section class="card"><h2>Anomalies</h2>{"".join(anomalies)}</section>
<div class="cols">
<section class="card"><h2>Likely causes <span class="hyp">hypotheses</span></h2><ul>{causes}</ul>
</section>
<section class="card"><h2>Recommended actions</h2><ol>{actions}</ol></section>
</div>
<section class="card"><h2>Grounding check</h2>
<div class="ground {"ok" if g.ok else "no"}"><span class="dot"></span><div>{e(_grounding_line(g))}
<details><summary>Tool calls made by the agent</summary><ol>{calls}</ol></details></div></div>
</section>
<footer>ad-insights-agent {e(__version__)} · generated {e(b.generated_at)} · KPI strip and
sparklines are computed from the database; the text above them is the agent's.</footer>
</div></body></html>
"""


def write_reports(b: ReportBundle, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    md = out / f"report-{b.report_date}.md"
    page = out / f"report-{b.report_date}.html"
    md.write_text(render_markdown(b), encoding="utf-8")
    page.write_text(render_html(b), encoding="utf-8")
    return md, page
