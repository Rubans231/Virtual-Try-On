"""
Exception hierarchy for the image-generation backend layer.

All backends should raise one of these (or let `ImageGenerationBackend.run`
wrap an unexpected exception into `InferenceError` automatically) rather than
letting raw torch/HTTP/IO exceptions escape to callers. This gives Celery
tasks and API routes one stable set of exception types to handle, regardless
of which backend is active.
"""
from __future__ import annotations

from typing import Optional


class GenerationError(Exception):
    """Base class for all image-generation backend failures."""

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


class BackendNotRegisteredError(GenerationError):
    """Raised when a requested backend name has no registered implementation,
    or is registered but disabled via configuration."""


class InvalidInputError(GenerationError):
    """Raised when required inputs (image paths, garment id, etc.) are
    missing or malformed. Not retryable."""


class ModelLoadError(GenerationError):
    """Raised when a backend fails to load its model/weights/client
    (e.g. missing weight files, unreachable ComfyUI server)."""


class InferenceError(GenerationError):
    """Raised when inference itself fails after the model/client loaded
    successfully."""
