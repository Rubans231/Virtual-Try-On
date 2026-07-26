"""
Gemini API backend — the fallback for machines that can't spare VRAM for a
local model (or don't have a GPU at all). Uses `google.generativeai`, the
same library already used by `extract_metadata_task` for garment captioning,
so no new dependency.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

from app.core.llm.base import LanguageModelBackend, Message
from app.core.llm.exceptions import LLMConnectionError, LLMResponseError


class GeminiBackend(LanguageModelBackend):
    name = "gemini"
    supports_vision = True

    def __init__(self) -> None:
        from app.core.config import settings

        self._api_key = settings.GEMINI_API_KEY
        self._model_name = settings.GEMINI_CHAT_MODEL

    def _complete(
        self, messages: List[Message], *, temperature: float, max_tokens: int, **kwargs: Any
    ) -> Tuple[str, Dict[str, Any]]:
        if not self._api_key:
            raise LLMConnectionError(
                "GEMINI_API_KEY is not configured", backend=self.name
            )

        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise LLMConnectionError(
                f"google-generativeai is not installed: {exc}", backend=self.name, cause=exc
            ) from exc

        genai.configure(api_key=self._api_key)

        system_text, history = self._to_gemini_format(messages)
        generation_config: Dict[str, Any] = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
        }
        if kwargs.get("expect_json"):
            generation_config["response_mime_type"] = "application/json"

        try:
            model = genai.GenerativeModel(
                self._model_name,
                system_instruction=system_text or None,
                generation_config=generation_config,
            )
            response = model.generate_content(history)
        except Exception as exc:  # google-generativeai raises its own exception types
            raise LLMConnectionError(
                f"Gemini API call failed: {exc}", backend=self.name, cause=exc
            ) from exc

        text = getattr(response, "text", None)
        if not text:
            raise LLMResponseError("Gemini returned an empty response", backend=self.name)

        usage = {}
        usage_meta = getattr(response, "usage_metadata", None)
        if usage_meta is not None:
            usage = {
                "prompt_tokens": getattr(usage_meta, "prompt_token_count", None),
                "completion_tokens": getattr(usage_meta, "candidates_token_count", None),
            }

        return text, usage

    @staticmethod
    def _to_gemini_format(messages: List[Message]) -> Tuple[str, List[Dict[str, Any]]]:
        """Gemini takes a `system_instruction` separately, and a history of
        {"role": "user"|"model", "parts": [text]} — translate from the
        OpenAI-style {"role": "system"|"user"|"assistant", "content": ...}
        this interface uses everywhere else."""
        system_parts: List[str] = []
        history: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg["role"]
            if role == "system":
                system_parts.append(msg["content"])
            elif role == "assistant":
                history.append({"role": "model", "parts": [msg["content"]]})
            else:
                history.append({"role": "user", "parts": [msg["content"]]})
        return "\n".join(system_parts), history

    def health_check(self) -> bool:
        # Deliberately not a live API call (that would cost a request every
        # health check) — just confirm the key is configured.
        return bool(self._api_key)
