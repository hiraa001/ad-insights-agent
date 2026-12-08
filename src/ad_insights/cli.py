"""Command line entry point: ``ad-insights``."""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .agent import AgentError, default_model, default_since, run_agent
from .analytics import AnalyticsError, to_date
from .anomalies import detect_anomalies, group_episodes
from .db import connect
from .ingest import IngestError, ingest_file
from .report import build_bundle, fmt_pct, fmt_value, write_reports
from .sample_data import write_sample
from .tools import ToolContext

DEFAULT_DB = "data/ad_insights.db"


def _db_path(args: argparse.Namespace) -> str:
    return args.db or os.environ.get("AD_INSIGHTS_DB") or DEFAULT_DB


def cmd_ingest(args: argparse.Namespace) -> int:
    files: list[str] = []
    for pattern in args.files:  # expand globs ourselves: Windows shells do not
        matches = sorted(glob.glob(pattern))
        files.extend(matches or [pattern])
    conn = connect(_db_path(args))
    status = 0
    for f in files:
        try:
            r = ingest_file(conn, f)
        except (OSError, IngestError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            status = 1
            continue
        print(f"{r.file_name}: {r.rows} rows ({r.platform}, {r.min_date} to {r.max_date})")
    print(f"database: {_db_path(args)}")
    return status


def cmd_anomalies(args: argparse.Namespace) -> int:
    conn = connect(_db_path(args))
    since = args.since or default_since(args.date)
    episodes = group_episodes(detect_anomalies(conn, since, args.date))
    if not episodes:
        print(f"No anomalies between {since} and {args.date}.")
        return 0
    for ep in episodes:
        a, m = ep["latest"], ep["metric"]
        print(
            f"[{ep['severity'].upper():8}] {ep['last_date']}  {ep['entity']:<30} {m:<12} "
            f"{fmt_value(m, a['value']):>12} vs median {fmt_value(m, a['baseline_median']):>12}"
            f"  {fmt_pct(a['change_pct'])}"
        )
    return 0


def _make_client(demo: bool) -> Any:
    if demo:
        from .fake_client import DemoClient

        return DemoClient()
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise AgentError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add a key, "
            "or run with --demo to see the pipeline without an API key."
        )
    import anthropic

    return anthropic.Anthropic()


def cmd_analyze(args: argparse.Namespace) -> int:
    conn = connect(_db_path(args))
    if not conn.execute("SELECT 1 FROM daily_metrics LIMIT 1").fetchone():
        print("error: the database is empty; run `ad-insights ingest` first", file=sys.stderr)
        return 1
    ctx = ToolContext(conn=conn, report_date=args.date)
    client = _make_client(args.demo)
    model = "scripted-demo" if args.demo else (args.model or default_model())
    result = run_agent(client, ctx, model=model, since=args.since)
    bundle = build_bundle(conn, result, args.date, "demo" if args.demo else "live")
    md, page = write_reports(bundle, args.out)
    transcript = Path(args.out) / f"report-{args.date}.tool-calls.json"
    transcript.write_text(
        json.dumps([asdict(c) for c in result.tool_calls], indent=2), encoding="utf-8"
    )

    if args.demo:
        print("DEMO MODE: a scripted stand-in for Claude drove the tools. No API calls were made.")
    else:
        print(
            f"model: {result.model} · turns: {result.turns} · tokens in/out: "
            f"{result.input_tokens}/{result.output_tokens}"
        )
    print(f"tool calls: {len(result.tool_calls)}")
    g = result.grounding
    print(
        "grounding: ok"
        if g.ok
        else f"grounding: {len(g.unmatched)} unverified numbers: {', '.join(g.unmatched)}"
    )
    print(f"wrote {md}\nwrote {page}\nwrote {transcript}")
    return 0 if g.ok or not args.strict else 2


def cmd_sample(args: argparse.Namespace) -> int:
    for path in write_sample(args.out, end=to_date(args.end), days=args.days):
        print(f"wrote {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="ad-insights",
        description="Turn AdMob-style and Google Ads-style exports into a daily insights report.",
    )
    p.add_argument("--db", help=f"SQLite database path (default: $AD_INSIGHTS_DB or {DEFAULT_DB})")
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("ingest", help="load CSV exports into the database")
    s.add_argument("files", nargs="+", help="CSV files or glob patterns")
    s.set_defaults(func=cmd_ingest)

    s = sub.add_parser("analyze", help="run the agent and write the daily report")
    s.add_argument("--date", required=True, help="report date, YYYY-MM-DD")
    s.add_argument("--since", help="first date to scan for anomalies (default: date - 6 days)")
    s.add_argument(
        "--demo",
        action="store_true",
        help="offline demo: scripted stand-in for Claude, no API key needed",
    )
    s.add_argument("--model", help="model id (default: $ANTHROPIC_MODEL or claude-sonnet-5-5)")
    s.add_argument("--out", default="reports", help="output folder (default: reports)")
    s.add_argument(
        "--strict",
        action="store_true",
        help="exit with code 2 if any number in the report is not found in tool results",
    )
    s.set_defaults(func=cmd_analyze)

    s = sub.add_parser("anomalies", help="print the rule-based anomalies (no agent)")
    s.add_argument("--date", required=True, help="last date to scan, YYYY-MM-DD")
    s.add_argument("--since", help="first date to scan (default: date - 6 days)")
    s.set_defaults(func=cmd_anomalies)

    s = sub.add_parser("sample", help="write the SYNTHETIC sample CSVs")
    s.add_argument("--out", default="data/sample")
    s.add_argument("--end", default="2026-11-30", help="last day (default 2026-11-30)")
    s.add_argument("--days", type=int, default=60)
    s.set_defaults(func=cmd_sample)
    return p


def load_env() -> None:
    """Read ANTHROPIC_API_KEY / ANTHROPIC_MODEL / AD_INSIGHTS_DB from a .env file, if any."""
    from dotenv import load_dotenv

    load_dotenv()


def main(argv: list[str] | None = None) -> int:
    load_env()
    args = build_parser().parse_args(argv)
    try:
        return args.func(args)
    except (AgentError, AnalyticsError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
