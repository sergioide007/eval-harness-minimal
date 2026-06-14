"""adapters — outer ring. FakeJudgeClient (offline) and the real Anthropic judge."""

from .fake import FakeJudgeClient

__all__ = ["FakeJudgeClient"]
