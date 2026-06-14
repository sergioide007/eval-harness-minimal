"""
suite — turn isolated evals into a regression suite (Chapter 13).

"An isolated eval is an anecdote; a suite is engineering." This module runs the
pyramid in the right order — cheap deterministic checks first, the paid LLM judge
only when they pass — aggregates pass rate *and* cost, and exposes a build gate so
CI can fail when quality drops or cost spikes. Changing a prompt without running this
is, in the book's words, a commit straight to main.

Two design choices worth their comments:

  * Cheap-first short-circuit. If a free Level-1 check fails, the judge is not called.
    You do not pay a model to confirm what `len(output.split())` already proved.
  * Tagged subsets. A case can be tagged (e.g. "unanswerable"). The report breaks
    pass rate down by tag, so the honest-"I don't know" subset of Exercise 13.1 —
    the cases whose answer is deliberately *not* in the corpus — is measured on its
    own, instead of being hidden inside an average that only rewards what the system
    already knows.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

from .checks import Check, CheckResult, run_checks
from .judge import Judgment, LlmJudge


@dataclass(frozen=True)
class Case:
    """One regression case: an output under test, its checks and its criteria."""

    id: str
    output: str
    checks: Sequence[Check] = ()
    criteria: Sequence[str] = ()
    tags: frozenset[str] = frozenset()


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    level1: list[CheckResult]
    judgment: Judgment | None
    passed: bool
    tokens: int
    tags: frozenset[str]

    @property
    def level1_passed(self) -> bool:
        return all(r.passed for r in self.level1)


@dataclass
class SuiteReport:
    results: list[CaseResult] = field(default_factory=list)

    @property
    def total(self) -> int:
        return len(self.results)

    @property
    def passed(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def pass_rate(self) -> float:
        return self.passed / self.total if self.total else 0.0

    @property
    def total_tokens(self) -> int:
        return sum(r.tokens for r in self.results)

    def pass_rate_for_tag(self, tag: str) -> float:
        tagged = [r for r in self.results if tag in r.tags]
        if not tagged:
            return 0.0
        return sum(1 for r in tagged if r.passed) / len(tagged)

    def meets_gate(self, min_pass_rate: float) -> bool:
        """The CI gate. Quality below the line fails the build — on purpose."""
        return self.pass_rate >= min_pass_rate

    def summary(self) -> dict:
        return {
            "cases": self.total,
            "passed": self.passed,
            "pass_rate": round(self.pass_rate, 4),
            "total_judge_tokens": self.total_tokens,
        }


class EvalSuite:
    """Runs cases through the pyramid and aggregates a report."""

    def __init__(self, judge: LlmJudge) -> None:
        self._judge = judge

    def run(self, cases: Sequence[Case]) -> SuiteReport:
        return SuiteReport(results=[self._run_case(c) for c in cases])

    def _run_case(self, case: Case) -> CaseResult:
        level1 = run_checks(case.output, case.checks)
        level1_ok = all(r.passed for r in level1)

        judgment: Judgment | None = None
        # Cheap-first: only spend judge tokens on outputs that cleared the free bar.
        if level1_ok and case.criteria:
            judgment = self._judge.evaluate(case.output, case.criteria)

        passed = level1_ok and (judgment.passed if judgment is not None else True)
        return CaseResult(
            case_id=case.id,
            level1=level1,
            judgment=judgment,
            passed=passed,
            tokens=judgment.tokens if judgment else 0,
            tags=case.tags,
        )
