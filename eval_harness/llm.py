"""
llm — the provider-agnostic port the judge depends on.

Same dependency rule as the rest of the book's code (Martin, 2017): the harness
imports this port, never `anthropic` or `openai`. That is what lets the whole suite
run offline against a Fake judge — and a test suite you cannot run offline, for free,
is a test suite that will quietly rot.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol


@dataclass(frozen=True)
class JudgeResponse:
    """Raw text from the judge model plus the tokens it cost.

    Cost is first-class because Chapter 13's transversal rule is non-negotiable:
    every eval reports cost *beside* quality (Kapoor et al., 2024). A change that
    lifts pass rate from 88% to 91% by tripling tokens is a business decision, not
    an improvement — and you cannot make it without both numbers in view."""

    text: str
    input_tokens: int
    output_tokens: int

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


class LlmClient(Protocol):
    """The port. Anything that turns a (system, user) prompt into a JudgeResponse."""

    def judge(self, system: str, user: str) -> JudgeResponse: ...
