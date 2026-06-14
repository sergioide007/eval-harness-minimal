"""
fake — an offline, scripted judge for demos and tests.

It returns canned structured JSON so the whole suite runs with no API key. The
mapping is keyed by a fragment of the output under evaluation, which keeps tests
deterministic and lets them assert on the *harness* (pyramid ordering, cost
aggregation, the build gate) rather than on a real model's wording.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Mapping

from ..llm import JudgeResponse


@dataclass
class FakeJudgeClient:
    """Returns a canned verdict per output fragment. Records every call."""

    # Map a fragment of the evaluated output -> the JSON verdict to return.
    verdicts: Mapping[str, dict]
    default_verdict: dict | None = None
    calls: list[str] = field(default_factory=list)

    def judge(self, system: str, user: str) -> JudgeResponse:
        self.calls.append(user)
        verdict = self._match(user)
        text = json.dumps(verdict)
        return JudgeResponse(
            text=text,
            input_tokens=max(1, len(system) + len(user)) // 4,
            output_tokens=max(1, len(text)) // 4,
        )

    def _match(self, user: str) -> dict:
        for fragment, verdict in self.verdicts.items():
            if fragment.lower() in user.lower():
                return verdict
        if self.default_verdict is not None:
            return self.default_verdict
        return {
            "evaluations": [],
            "global_score": 0.0,
            "verdict": "FAIL",
            "main_reason": "no canned verdict matched this output",
        }
