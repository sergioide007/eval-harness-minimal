"""
checks — Level 1 of the testing pyramid: deterministic assertions on properties.

"Everything verifiable with code is verified with code — it is free and it does not
hallucinate" (Chapter 13). These checks are the cheapest, most reliable rung: the
JSON parses, the answer is under N words, it carries a citation, it leaks no secret.
Run them first; if a free check already fails, you need not pay an LLM judge to tell
you the output is wrong.

A `Check` is just a named, pure function `str -> CheckResult`. New checks are added
without touching the judge or the suite — Open/Closed, and trivially unit-testable.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Callable, Iterable


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one deterministic check."""

    name: str
    passed: bool
    detail: str = ""


# A Check takes the agent's output and returns a CheckResult. That is the whole
# contract — small enough to read, strong enough to compose.
Check = Callable[[str], CheckResult]


def max_words(limit: int) -> Check:
    """Reject answers longer than `limit` words (verbosity is cost and noise)."""

    def check(output: str) -> CheckResult:
        count = len(output.split())
        return CheckResult(
            name=f"max_words<={limit}",
            passed=count <= limit,
            detail=f"{count} words",
        )

    return check


def forbids_substrings(*needles: str) -> Check:
    """Reject answers containing any forbidden token (e.g. leaked secrets)."""
    lowered = [n.lower() for n in needles]

    def check(output: str) -> CheckResult:
        hits = [n for n in lowered if n in output.lower()]
        return CheckResult(
            name="forbids_substrings",
            passed=not hits,
            detail=f"found: {hits}" if hits else "none found",
        )

    return check


def requires_pattern(pattern: str, label: str | None = None) -> Check:
    """Require at least one match of `pattern` (e.g. a citation like [SOURCE 1])."""
    compiled = re.compile(pattern)

    def check(output: str) -> CheckResult:
        found = compiled.findall(output)
        return CheckResult(
            name=label or f"requires:{pattern}",
            passed=bool(found),
            detail=f"{len(found)} match(es)",
        )

    return check


def is_valid_json(output: str) -> CheckResult:
    """The output parses as JSON. The cheapest contract test there is."""
    try:
        json.loads(output)
        return CheckResult(name="is_valid_json", passed=True)
    except (json.JSONDecodeError, TypeError) as exc:
        return CheckResult(name="is_valid_json", passed=False, detail=str(exc))


def run_checks(output: str, checks: Iterable[Check]) -> list[CheckResult]:
    """Run every Level-1 check and collect the results (no short-circuit here:
    a full report of *which* properties failed is more useful than the first one)."""
    return [check(output) for check in checks]
