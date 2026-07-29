"""
Exception hierarchy for the language-model backend layer. Mirrors
`app.core.generation.exceptions` deliberately — same shape, same reasoning:
one stable set of exception types regardless of which backend (local Gemma
via llama-server, or the Gemini API) is active.
"""
from __future__ import annotations

from typing import Optional


class LLMError(Exception):
    """Base class for all language-model backend failures."""

    def __init__(
        self,
        message: str,
        *,
        backend: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.cause = cause

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        base = super().__str__()
        return f"[{self.backend}] {base}" if self.backend else base


class BackendNotRegisteredError(LLMError):
    """Raised when a requested backend name has no registered implementation,
    or is registered but disabled via configuration."""


class LLMConnectionError(LLMError):
    """Raised when the backend's server/API is unreachable (llama-server not
    running, Gemini network failure, auth failure, etc.)."""


class LLMResponseError(LLMError):
    """Raised when the backend responded but the response couldn't be used
    (malformed JSON when structured output was requested, empty completion,
    content filtered, etc.)."""
