"""
anthropic_client — the real judge adapter. The only file that imports the SDK.

Install with `pip install anthropic` and set ANTHROPIC_API_KEY. The import is lazy so
the package — and the offline suite — never requires the SDK. The judge runs on the
most capable tier on purpose: judging is the one place where reasoning quality
changes the verdict, and a cheap judge is a false economy.

Note on structured output: production code should request the provider's JSON/schema
mode so the verdict is guaranteed parseable. Here we ask for JSON in the prompt and
parse it, to keep the adapter readable and SDK-version-agnostic.
"""

from __future__ import annotations

from ..llm import JudgeResponse

# Ephemeral — verify before deploying.
DEFAULT_JUDGE_MODEL = "claude-opus-4-8"


class AnthropicJudgeClient:
    def __init__(self, model: str = DEFAULT_JUDGE_MODEL, max_tokens: int = 2048) -> None:
        import anthropic  # lazy: keeps the SDK optional

        self._client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY from the env
        self._model = model
        self._max_tokens = max_tokens

    def judge(self, system: str, user: str) -> JudgeResponse:
        response = self._client.messages.create(
            model=self._model,
            max_tokens=self._max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        text = "".join(b.text for b in response.content if b.type == "text")
        return JudgeResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )
