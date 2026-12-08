from __future__ import annotations

import pytest

from ad_insights.agent import run_agent
from ad_insights.fake_client import DemoClient
from ad_insights.report import build_bundle, render_html, render_markdown, tone, write_reports
from ad_insights.tools import ToolContext

from .conftest import REPORT_DATE


@pytest.fixture
def bundle(sample_conn):
    ctx = ToolContext(conn=sample_conn, report_date=REPORT_DATE)
    result = run_agent(DemoClient(), ctx, model="scripted-demo")
    return build_bundle(sample_conn, result, REPORT_DATE, "demo")


def test_markdown_has_every_section(bundle) -> None:
    md = render_markdown(bundle)
    for heading in (
        "## Headline",
        "## Key numbers",
        "## Anomalies",
        "## Likely causes (hypotheses, not confirmed)",
        "## Recommended actions",
        "## Grounding check",
        "## Tool calls",
    ):
        assert heading in md
    assert "Demo mode" in md
    assert "SYNTHETIC" in md
    assert "| AdMob | Revenue |" in md
    assert "[CRITICAL]" in md


def test_html_is_self_contained_and_labelled(bundle) -> None:
    page = render_html(bundle)
    assert page.startswith("<!doctype html>")
    assert "<script" not in page and "http" not in page  # inline CSS, no external assets
    assert "Demo mode · scripted agent" in page
    assert "Synthetic data" in page
    assert page.count("<svg") == len(bundle.report["anomalies"])  # one sparkline each
    assert "were found in tool results" in page


def test_agent_text_is_escaped(bundle) -> None:
    bundle.report["headline"] = "<script>alert(1)</script>"
    page = render_html(bundle)
    assert "<script>alert" not in page
    assert "&lt;script&gt;" in page


def test_live_mode_shows_model_and_failed_grounding(bundle) -> None:
    from ad_insights.grounding import Grounding

    bundle.mode, bundle.model = "live", "claude-sonnet-5-5"
    bundle.grounding = Grounding(checked=5, unmatched=["42"])
    page = render_html(bundle)
    assert "Model: claude-sonnet-5-5" in page
    assert "1 of 5 numbers were not found" in page


def test_write_reports(bundle, tmp_path) -> None:
    md, page = write_reports(bundle, tmp_path)
    assert md.name == f"report-{REPORT_DATE}.md" and md.read_text(encoding="utf-8")
    assert page.name == f"report-{REPORT_DATE}.html" and page.stat().st_size > 2000


def test_tone_respects_metric_direction() -> None:
    assert tone("revenue", -10.0) == "bad"
    assert tone("cpa", -10.0) == "good"
    assert tone("cost", 50.0) == "flat"
    assert tone("ctr", None) == "flat"
