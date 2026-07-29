"""
The LanguageModelBackend interface — deliberately mirrors
`app.core.generation.base.ImageGenerationBackend`. Same reasoning: the
stylist (and, later, garment captioning if you choose to migrate it) should
only ever depend on this interface and the registry, never import a
concrete backend (local Gemma / Gemini) directly.

`run()` is the template method: timing, structured logging, error
normalization, and optional JSON-mode parsing happen here once. Subclasses
only implement `_complete()`.
"""
from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from app.core.llm.exceptions import LLMError, LLMResponseError

logger = logging.getLogger("vton.llm")

Message = Dict[str, str]  # {"role": "system"|"user"|"assistant", "content": "..."}


@dataclass
class LLMResponse:
    """Normalized return value from any backend's `run()` call."""

    text: str
    backend: str
    duration_seconds: float
    parsed_json: Optional[Any] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class LanguageModelBackend(ABC):
    """Common interface every language-model backend must implement."""

    #: Short, unique, config-friendly identifier, e.g. "gemma_local", "gemini".
    name: str = "base"

    #: Whether this backend can accept image inputs alongside text (both
    #: Gemma 3n and Gemini support this; a text-only backend would set False).
    supports_vision: bool = False

    def run(
        self,
        messages: List[Message],
        *,
        expect_json: bool = False,
        temperature: float = 0.3,
        max_tokens: int = 800,
        **kwargs: Any,
    ) -> LLMResponse:
        """
        Validate input, call `_complete`, time it, log structured
        start/success/failure events, optionally parse+validate JSON output,
        and normalize errors into `LLMError` subclasses.
        """
        if not messages:
            raise LLMResponseError("messages must be non-empty", backend=self.name)

        log_extra = {"backend": self.name, "message_count": len(messages), "expect_json": expect_json}
        logger.info("llm.start", extra=log_extra)
        start = time.perf_counter()

        try:
            text, usage = self._complete(
                messages, temperature=temperature, max_tokens=max_tokens, **kwargs
            )
        except LLMError as exc:
            duration = time.perf_counter() - start
            logger.error("llm.failed", extra={**log_extra, "duration_seconds": round(duration, 3), "error": str(exc)})
            raise
        except Exception as exc:
            duration = time.perf_counter() - start
            logger.error("llm.failed", extra={**log_extra, "duration_seconds": round(duration, 3), "error": str(exc)})
            raise LLMError(f"{self.name} backend failed: {exc}", backend=self.name, cause=exc) from exc

        duration = time.perf_counter() - start

        parsed_json = None
        if expect_json:
            parsed_json = self._extract_json(text)
            if parsed_json is None:
                logger.error(
                    "llm.invalid_json",
                    extra={**log_extra, "duration_seconds": round(duration, 3), "raw_text": text[:500]},
                )
                raise LLMResponseError(
                    f"{self.name} backend did not return valid JSON", backend=self.name
                )

        logger.info(
            "llm.completed",
            extra={**log_extra, "duration_seconds": round(duration, 3), "output_chars": len(text)},
        )

        return LLMResponse(
            text=text,
            backend=self.name,
            duration_seconds=round(duration, 3),
            parsed_json=parsed_json,
            metadata=usage or {},
        )

    @staticmethod
    def _extract_json(text: str) -> Optional[Any]:
        """Best-effort JSON extraction: handles a raw JSON object, or one
        wrapped in ```json ... ``` fences (small local models often add these
        even when told not to)."""
        candidate = text.strip()
        if candidate.startswith("```"):
            candidate = candidate.strip("`")
            if candidate.lower().startswith("json"):
                candidate = candidate[4:]
            candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            # Last resort: grab the outermost {...} span.
            start_idx, end_idx = candidate.find("{"), candidate.rfind("}")
            if start_idx != -1 and end_idx > start_idx:
                try:
                    return json.loads(candidate[start_idx : end_idx + 1])
                except (json.JSONDecodeError, ValueError):
                    return None
            return None

    @abstractmethod
    def _complete(
        self, messages: List[Message], *, temperature: float, max_tokens: int, **kwargs: Any
    ) -> Tuple[str, Dict[str, Any]]:
        """
        Run one completion. Must return `(text, usage_metadata_dict)`.
        Raise `LLMConnectionError` for unreachable server/auth failures, or
        let other exceptions propagate — `run()` normalizes them either way.
        """
        raise NotImplementedError

    def health_check(self) -> bool:
        """Optional: cheap reachability check (e.g. GET /health on
        llama-server). Default assumes reachable; override where a real
        check is worth the round-trip."""
        return True
