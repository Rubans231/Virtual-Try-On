"""
Local backend: Gemma 4 E4B (Google DeepMind, released April 2026, Apache 2.0)
served by llama-server (llama.cpp), talked to over its OpenAI-compatible
`/v1/chat/completions` endpoint via `httpx` (already a project dependency —
no new HTTP client needed).

Why llama-server over vLLM for this deployment: the rest of this repo is
already GGUF-native (Flux-2 Klein Q2, the Qwen3-4B CLIP node in the ComfyUI
workflow), llama-server has a far smaller VRAM/install footprint than vLLM's
PagedAttention allocator, and this app is single-user — vLLM's continuous
batching throughput advantage doesn't apply here. See
docs/llm_backends.md for the full reasoning and the docker-compose service.

Gemma 4 E4B is multimodal (text + image, and audio on this size), and ships
with native system-role support — no more folding system prompts into the
first user turn, which older small local models often needed. This same
backend can serve both the stylist's text reasoning and, if you choose to
migrate it later, `extract_metadata_task`'s garment captioning — see the
`supports_vision` flag.
"""

from __future__ import annotations

from typing import Any

from app.core.llm.base import LanguageModelBackend, Message
from app.core.llm.exceptions import LLMConnectionError, LLMResponseError


class GemmaLocalBackend(LanguageModelBackend):
    name = "gemma_local"
    supports_vision = True

    def __init__(self) -> None:
        # Lazy import so `httpx` (a real, already-installed dependency) is
        # the only thing required to instantiate this — no torch/vLLM here,
        # inference happens in the separate llama-server process.
        from app.core.config import settings

        self._base_url = settings.LOCAL_LLM_BASE_URL.rstrip("/")
        self._model_name = settings.LOCAL_LLM_MODEL_NAME
        self._timeout = settings.LOCAL_LLM_TIMEOUT_SECONDS

    def _complete(
        self,
        messages: list[Message],
        *,
        temperature: float,
        max_tokens: int,
        **kwargs: Any,
    ) -> tuple[str, dict[str, Any]]:
        import httpx

        payload: dict[str, Any] = {
            "model": self._model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if kwargs.get("expect_json"):
            # Supported by recent llama-server builds; if the running build
            # doesn't support it, it's simply ignored server-side rather
            # than erroring — the system-prompt instruction plus
            # `base._extract_json`'s fence-stripping is the real safety net.
            payload["response_format"] = {"type": "json_object"}

        try:
            response = httpx.post(
                f"{self._base_url}/v1/chat/completions",
                json=payload,
                timeout=self._timeout,
            )
            response.raise_for_status()
            data = response.json()
        except httpx.HTTPError as exc:
            raise LLMConnectionError(
                f"Could not reach llama-server at {self._base_url}: {exc}",
                backend=self.name,
                cause=exc,
            ) from exc

        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError) as exc:
            raise LLMResponseError(
                f"Unexpected llama-server response shape: {data}",
                backend=self.name,
                cause=exc,
            ) from exc

        usage = data.get("usage", {})
        return text, usage

    def health_check(self) -> bool:
        import httpx

        try:
            response = httpx.get(f"{self._base_url}/health", timeout=2.0)
            return response.status_code == 200
        except httpx.HTTPError:
            return False
