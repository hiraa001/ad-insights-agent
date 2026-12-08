from __future__ import annotations

from ad_insights.cli import main


def test_sample_ingest_analyze_demo(tmp_path, capsys) -> None:
    db = str(tmp_path / "ads.db")
    sample_dir = tmp_path / "sample"
    out = tmp_path / "reports"

    assert main(["--db", db, "sample", "--out", str(sample_dir)]) == 0
    assert main(["--db", db, "ingest", str(sample_dir / "*.csv")]) == 0
    assert main(["--db", db, "anomalies", "--date", "2026-11-30"]) == 0
    assert (
        main(
            ["--db", db, "analyze", "--date", "2026-11-30", "--demo", "--strict", "--out", str(out)]
        )
        == 0
    )

    printed = capsys.readouterr().out
    assert "DEMO MODE" in printed
    assert "grounding: ok" in printed
    assert "Run Tracker / Banner" in printed
    for suffix in (".md", ".html", ".tool-calls.json"):
        assert (out / f"report-2026-11-30{suffix}").exists()


def test_live_mode_needs_an_api_key(tmp_path, monkeypatch, capsys) -> None:
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr("ad_insights.cli.load_env", lambda: None)
    db = str(tmp_path / "ads.db")
    main(["--db", db, "sample", "--out", str(tmp_path)])
    main(["--db", db, "ingest", str(tmp_path / "*.csv")])
    assert main(["--db", db, "analyze", "--date", "2026-11-30"]) == 1
    assert "--demo" in capsys.readouterr().err


def test_analyze_on_an_empty_database(tmp_path, capsys) -> None:
    assert (
        main(["--db", str(tmp_path / "empty.db"), "analyze", "--date", "2026-11-30", "--demo"]) == 1
    )
    assert "database is empty" in capsys.readouterr().err


def test_bad_file_is_reported(tmp_path, capsys) -> None:
    bad = tmp_path / "bad.csv"
    bad.write_text("a,b\n1,2\n", encoding="utf-8")
    assert main(["--db", str(tmp_path / "x.db"), "ingest", str(bad)]) == 1
    assert "no AdMob or Google Ads header" in capsys.readouterr().err
