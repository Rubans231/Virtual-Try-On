"""
The ImageGenerationBackend interface.

Every try-on generation engine (Stable Diffusion inpainting, Flux 2 /
ComfyUI, SDXL, Krea, or any future provider) implements this interface.
Callers — Celery tasks, API routes, scripts, notebooks — should only ever
depend on `ImageGenerationBackend` / `get_backend()` from the registry, and
never import a concrete backend class directly. That's what makes swapping
or adding providers a config change instead of a code change.

Design notes:
- `run()` is a template method: it validates input, times the call, emits
  structured start/success/failure log events, and normalizes any exception
  into a `GenerationError`. Subclasses only implement `_generate()`.
- This means every backend gets consistent timing metrics + structured
  logging + error handling "for free" — a new backend can't forget to add
  it, because there's nowhere to forget it.
"""

from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from app.core.generation.exceptions import (
    GenerationError,
    InferenceError,
    InvalidInputError,
)

logger = logging.getLogger("vton.generation")


@dataclass
class GenerationResult:
    """Normalized return value from any backend's `run()` call."""

    output_path: str
    backend: str
    duration_seconds: float
    metadata: dict[str, Any] = field(default_factory=dict)


class ImageGenerationBackend(ABC):
    """Common interface every image-generation backend must implement."""

    #: Short, unique, config-friendly identifier, e.g. "inpainting", "flux_transformer".
    name: str = "base"

    def run(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> GenerationResult:
        """
        Validate inputs, run `_generate`, time it, log structured events, and
        return a `GenerationResult`. Raises a `GenerationError` subclass on
        any failure — callers only need to catch `GenerationError`.
        """
        self._validate_inputs(person_image_path, garment_image_path)

        log_extra = {
            "backend": self.name,
            "person_image": person_image_path,
            "garment_image": garment_image_path,
        }
        logger.info("generation.start", extra=log_extra)
        start = time.perf_counter()

        try:
            output_path, metadata = self._generate(
                person_image_path, garment_image_path, **kwargs
            )
        except GenerationError as exc:
            duration = time.perf_counter() - start
            logger.error(
                "generation.failed",
                extra={
                    **log_extra,
                    "duration_seconds": round(duration, 3),
                    "error": str(exc),
                },
            )
            raise
        except Exception as exc:  # normalize anything unexpected
            duration = time.perf_counter() - start
            logger.error(
                "generation.failed",
                extra={
                    **log_extra,
                    "duration_seconds": round(duration, 3),
                    "error": str(exc),
                },
            )
            raise InferenceError(
                f"{self.name} backend failed: {exc}", backend=self.name, cause=exc
            ) from exc

        duration = time.perf_counter() - start
        logger.info(
            "generation.completed",
            extra={
                **log_extra,
                "duration_seconds": round(duration, 3),
                "output_path": output_path,
            },
        )

        return GenerationResult(
            output_path=output_path,
            backend=self.name,
            duration_seconds=round(duration, 3),
            metadata=metadata or {},
        )

    @staticmethod
    def _validate_inputs(person_image_path: str, garment_image_path: str) -> None:
        if not person_image_path:
            raise InvalidInputError("person_image_path is required")
        if not garment_image_path:
            raise InvalidInputError("garment_image_path is required")

    @abstractmethod
    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> tuple[str, dict[str, Any]]:
        """
        Run inference. Must return `(output_path, metadata_dict)`.

        Implementations should raise `ModelLoadError` / `InferenceError` for
        expected failure modes; any other exception raised here is still
        caught and normalized by `run()`, so it's safe either way.
        """
        raise NotImplementedError

    def warmup(self) -> None:
        """Optional: eagerly load weights/clients ahead of the first request.
        No-op by default — override if startup latency matters for this backend."""

    def shutdown(self) -> None:
        """Optional: free resources (VRAM, sessions, connections).
        No-op by default."""
