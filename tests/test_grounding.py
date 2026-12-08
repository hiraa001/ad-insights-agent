from __future__ import annotations

from ad_insights.grounding import check_grounding, numbers_in_text, report_texts


def test_numbers_in_text_skips_dates_and_ids() -> None:
    text = (
        "Spend $2,085.37 on 2026-11-30 (+170.6%) for ca-app-pub-0000000000000000/1000000001 "
        "and campaign 20000000002."
    )
    assert numbers_in_text(text) == ["2,085.37", "170.6"]


def test_numbers_match_at_the_precision_written() -> None:
    tool_output = '{"value": 2085.37, "change_pct": -170.6, "baseline": 770.55}'
    result = check_grounding(["Spend $2,085.37 (+170.6%, about 171%) vs $770.55."], [tool_output])
    assert result.ok
    assert result.checked == 4


def test_made_up_numbers_are_reported() -> None:
    result = check_grounding(["Revenue fell 3x to $999.99."], ['{"value": 12.5}'])
    assert not result.ok
    assert result.unmatched == ["3", "999.99"]


def test_numbers_inside_tool_strings_and_inputs_count() -> None:
    payloads = ['{"current_window": "2026-11-24 to 2026-11-30"}', {"days": 28}]
    assert check_grounding(["Over 28 days."], payloads).ok


def test_window_lengths_used_by_the_prompt_are_allowed() -> None:
    assert check_grounding(["The 7-day and 14-day views agree."], []).ok


def test_report_texts_collects_every_free_text_field() -> None:
    report = {
        "headline": "H",
        "anomalies": [
            {"title": "T", "evidence": "E", "entity": "x", "metric": "m", "severity": "warning"}
        ],
        "likely_causes": ["C"],
        "actions": ["A"],
    }
    assert report_texts(report) == ["H", "T", "E", "C", "A"]
