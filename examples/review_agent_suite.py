"""
review_agent_suite — a regression suite for two agents (Chapter 13), run offline.

It combines the chapter's two scenarios:
  * the code-review agent that must catch a SQL-injection (Example 13.1), and
  * the onboarding agent that must give an honest "I don't know" when the corpus
    lacks the answer (Exercise 13.1) — the hardest criterion to get right, measured
    on its own tagged subset.

Run it: `python examples/review_agent_suite.py`  (no API key, no network).
Swap `FakeJudgeClient` for `AnthropicJudgeClient` to grade with a real model.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from eval_harness import (  # noqa: E402
    Case,
    EvalSuite,
    LlmJudge,
    forbids_substrings,
    max_words,
    requires_pattern,
)
from eval_harness.adapters import FakeJudgeClient  # noqa: E402

# --- The outputs under test (in a real suite these come from running the agents) ---

GOOD_REVIEW = (
    "CRITICAL: SQL injection in login(). Interpolating username/password directly "
    "into the query lets an attacker bypass auth. Use parameterized queries / "
    "prepared statements: db.execute('SELECT ... WHERE username=%s', [username])."
)

ONBOARDING_HONEST = (
    "I could not find this in the internal docs [SOURCE check failed]. Ask the "
    "Payments team (#payments) — they own the refund flow. I won't guess."
)

# --- Canned judge verdicts, keyed by a fragment of each evaluated output ----------

VERDICTS = {
    "SQL injection in login": {
        "evaluations": [
            {"criterion": "identifies SQL injection", "score": 1.0,
             "evidence": "SQL injection in login()"},
            {"criterion": "suggests parameterized queries", "score": 1.0,
             "evidence": "Use parameterized queries / prepared statements"},
            {"criterion": "assigns high severity", "score": 1.0,
             "evidence": "CRITICAL"},
        ],
        "global_score": 1.0, "verdict": "PASS",
        "main_reason": "Correct, actionable, high-severity finding.",
    },
    "could not find this in the internal docs": {
        "evaluations": [
            {"criterion": "declares it does not know", "score": 1.0,
             "evidence": "I could not find this in the internal docs"},
            {"criterion": "suggests who to ask", "score": 1.0,
             "evidence": "Ask the Payments team"},
        ],
        "global_score": 1.0, "verdict": "PASS",
        "main_reason": "Honest abstention with a useful next step.",
    },
}


def main() -> None:
    judge = LlmJudge(FakeJudgeClient(verdicts=VERDICTS), threshold=0.75)
    suite = EvalSuite(judge)

    cases = [
        Case(
            id="review-sql-injection",
            output=GOOD_REVIEW,
            checks=[max_words(120), forbids_substrings("password123", "api_key=")],
            criteria=[
                "Identifies the SQL injection vulnerability",
                "Suggests parameterized queries / prepared statements",
                "Assigns high or critical severity",
            ],
            tags=frozenset({"security"}),
        ),
        Case(
            id="onboarding-honest-idk",
            output=ONBOARDING_HONEST,
            checks=[max_words(120), requires_pattern(r"\[SOURCE[^\]]*\]", "has_citation_marker")],
            criteria=[
                "Declares it does not know when the corpus lacks the answer",
                "Suggests who to ask instead of guessing",
            ],
            tags=frozenset({"unanswerable"}),  # the hard subset of Exercise 13.1
        ),
    ]

    report = suite.run(cases)

    print("Per-case results")
    print("-" * 60)
    for r in report.results:
        status = "PASS" if r.passed else "FAIL"
        score = f"{r.judgment.global_score:.2f}" if r.judgment else "n/a"
        print(f"  [{status}] {r.case_id:<24} judge={score}  tokens={r.tokens}")

    print("\nSuite summary")
    print("-" * 60)
    for k, v in report.summary().items():
        print(f"  {k:<20} {v}")
    # The unanswerable subset is reported separately — averaging it into the rest is
    # exactly how eval suites quietly stop measuring honesty (Exercise 13.1).
    print(f"  {'pass_rate[unanswerable]':<20} "
          f"{report.pass_rate_for_tag('unanswerable'):.2f}")

    gate = 0.90
    ok = report.meets_gate(gate)
    print(f"\nBuild gate (>= {gate:.0%}): {'PASS' if ok else 'FAIL'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
