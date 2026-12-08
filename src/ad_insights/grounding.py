"""Check that every number in the agent's report came from a tool result.

The system prompt tells the model to copy numbers from tool results and never to
compute its own. This module verifies it after the fact: it pulls every number
out of the report text and looks for it among the numbers in the tool inputs and
outputs of the run. A report number matches a tool number when they are equal at
the report number's precision, so "$2,085.37", "2085.37" and "+170.6%" all match
the raw values 2085.37 and 170.6, and "171%" also matches 170.6.

Dates are stripped first. A few window lengths that the prompt itself uses
(1, 7 and 14 days) are always allowed.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
# Ids such as ca-app-pub-0000000000000000/1000000001 or a 10+ digit campaign id.
ID_RE = re.compile(r"\b[a-z]+(?:-[a-z]+)*-\d[\w/-]*|\b\d{10,}\b", re.IGNORECASE)
NUMBER_RE = re.compile(r"(?<![\w.])\d{1,3}(?:,\d{3})+(?:\.\d+)?|(?<![\w.])\d+(?:\.\d+)?")

ALWAYS_ALLOWED = frozenset({1.0, 7.0, 14.0})


@dataclass(frozen=True)
class Grounding:
    checked: int
    unmatched: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.unmatched


def numbers_in_text(text: str) -> list[str]:
    """Numeric tokens in prose, as written (dates and ids removed)."""
    text = ID_RE.sub(" ", DATE_RE.sub(" ", text))
    return NUMBER_RE.findall(text)


def _walk(value: Any) -> Iterable[float]:
    if isinstance(value, bool):
        return
    if isinstance(value, int | float):
        yield abs(float(value))
    elif isinstance(value, str):
        for token in numbers_in_text(value):
            yield float(token.replace(",", ""))
    elif isinstance(value, dict):
        for v in value.values():
            yield from _walk(v)
    elif isinstance(value, list):
        for v in value:
            yield from _walk(v)


def numbers_in_tool_data(payloads: Iterable[str | dict[str, Any]]) -> set[float]:
    """All numbers in tool inputs/outputs (JSON text or already-parsed dicts)."""
    found: set[float] = set()
    for payload in payloads:
        if isinstance(payload, str):
            with contextlib.suppress(json.JSONDecodeError):
                payload = json.loads(payload)
        found.update(_walk(payload))
    return found


def _matches(token: str, known: set[float]) -> bool:
    clean = token.replace(",", "")
    value = float(clean)
    places = len(clean.split(".")[1]) if "." in clean else 0
    if value in ALWAYS_ALLOWED:
        return True
    return any(round(k, places) == value for k in known)


def check_grounding(report_texts: Iterable[str], tool_payloads: Iterable[str | dict]) -> Grounding:
    known = numbers_in_tool_data(tool_payloads)
    tokens = [t for text in report_texts for t in numbers_in_text(text)]
    unmatched = sorted({t for t in tokens if not _matches(t, known)})
    return Grounding(checked=len(tokens), unmatched=unmatched)


def report_texts(report: dict[str, Any]) -> list[str]:
    """The free-text fields of a submitted report, in reading order."""
    texts = [report.get("headline", "")]
    for a in report.get("anomalies", []):
        texts += [a.get("title", ""), a.get("evidence", "")]
    texts += list(report.get("likely_causes", []))
    texts += list(report.get("actions", []))
    return texts
