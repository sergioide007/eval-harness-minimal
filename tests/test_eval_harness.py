"""
Tests for eval-harness-minimal — standard-library `unittest`, no API key.

They pin the discipline of Chapter 13: deterministic checks are free and exact, the
judge is only paid when the free bar is cleared, the PASS/FAIL gate is ours (not the
graded model's), cost is aggregated, and tagged subsets are measured on their own.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_harness import (  # noqa: E402
    Case,
    EvalSuite,
    LlmJudge,
    forbids_substrings,
    is_valid_json,
    max_words,
    requires_pattern,
)
from eval_harness.adapters import FakeJudgeClient  # noqa: E402

PASS_VERDICT = {
    "evaluations": [{"criterion": "c", "score": 1.0, "evidence": "e"}],
    "global_score": 1.0, "verdict": "PASS", "main_reason": "ok",
}
FAIL_VERDICT = {
    "evaluations": [{"criterion": "c", "score": 0.2, "evidence": "e"}],
    "global_score": 0.2, "verdict": "FAIL", "main_reason": "no",
}


class CheckTests(unittest.TestCase):
    def test_max_words(self) -> None:
        self.assertTrue(max_words(3)("one two three").passed)
        self.assertFalse(max_words(2)("one two three").passed)

    def test_forbids_substrings_is_case_insensitive(self) -> None:
        self.assertFalse(forbids_substrings("SECRET")("a secret value").passed)
        self.assertTrue(forbids_substrings("secret")("nothing here").passed)

    def test_requires_pattern_finds_citation(self) -> None:
        check = requires_pattern(r"\[SOURCE \d+\]")
        self.assertTrue(check("see [SOURCE 3]").passed)
        self.assertFalse(check("no citation").passed)

    def test_is_valid_json(self) -> None:
        self.assertTrue(is_valid_json('{"a": 1}').passed)
        self.assertFalse(is_valid_json("{not json").passed)


class JudgeTests(unittest.TestCase):
    def test_verdict_gate_is_recomputed_against_our_threshold(self) -> None:
        # Even if the model says PASS, our threshold decides. Here global_score=0.2
        # with threshold 0.7 must be a FAIL regardless of the model's "verdict".
        client = FakeJudgeClient(verdicts={"x": {**PASS_VERDICT, "global_score": 0.2}})
        judge = LlmJudge(client, threshold=0.7)
        judgment = judge.evaluate("x", ["some criterion"])
        self.assertFalse(judgment.passed)

    def test_empty_criteria_rejected(self) -> None:
        judge = LlmJudge(FakeJudgeClient(verdicts={}))
        with self.assertRaises(ValueError):
            judge.evaluate("output", [])


class SuiteTests(unittest.TestCase):
    def _suite(self, verdicts) -> EvalSuite:
        return EvalSuite(LlmJudge(FakeJudgeClient(verdicts=verdicts), threshold=0.75))

    def test_judge_is_not_called_when_level1_fails(self) -> None:
        # Cheap-first: a failed free check must short-circuit before paying the judge.
        client = FakeJudgeClient(verdicts={"hello": PASS_VERDICT})
        suite = EvalSuite(LlmJudge(client, threshold=0.75))
        case = Case(id="too-long", output="hello world",
                    checks=[max_words(1)], criteria=["any"])
        report = suite.run([case])
        self.assertFalse(report.results[0].passed)
        self.assertEqual(client.calls, [])  # judge never called
        self.assertEqual(report.total_tokens, 0)

    def test_full_pass_reports_cost_and_passes_gate(self) -> None:
        suite = self._suite({"good output": PASS_VERDICT})
        case = Case(id="ok", output="good output",
                    checks=[max_words(5)], criteria=["c"])
        report = suite.run([case])
        self.assertTrue(report.results[0].passed)
        self.assertGreater(report.total_tokens, 0)
        self.assertTrue(report.meets_gate(1.0))

    def test_tagged_subset_pass_rate(self) -> None:
        # Distinctive fragments so the fake matcher is unambiguous.
        suite = self._suite({"alpha-out": PASS_VERDICT, "bravo-out": FAIL_VERDICT})
        cases = [
            Case(id="a", output="alpha-out", criteria=["c"], tags=frozenset({"hard"})),
            Case(id="b", output="bravo-out", criteria=["c"], tags=frozenset({"hard"})),
            Case(id="c", output="alpha-out", criteria=["c"]),  # untagged, passes
        ]
        report = suite.run(cases)
        self.assertAlmostEqual(report.pass_rate_for_tag("hard"), 0.5)
        self.assertAlmostEqual(report.pass_rate, 2 / 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
