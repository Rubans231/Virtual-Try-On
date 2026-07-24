"""
Adapter around the existing Flux 2 Klein (ComfyUI) pipeline
(`app.core.comfyui_pipeline.comfyui_pipeline`).

Inference happens out-of-process in the `comfyui` container; this class
wraps the existing HTTP client so callers go through the same interface
as every other backend. `comfyui_pipeline.py` itself is untouched.
"""

from __future__ import annotations

from typing import Any

from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import InferenceError, ModelLoadError


class FluxTransformerBackend(ImageGenerationBackend):
    name = "flux_transformer"

    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> tuple[str, dict[str, Any]]:
        try:
            from app.core.comfyui_pipeline import comfyui_pipeline
        except Exception as exc:
            raise ModelLoadError(
                f"Could not import the ComfyUI client: {exc}",
                backend=self.name,
                cause=exc,
            ) from exc

        try:
            output_path = comfyui_pipeline.run(person_image_path, garment_image_path)
        except Exception as exc:
            raise InferenceError(
                f"Flux/ComfyUI inference failed: {exc}", backend=self.name, cause=exc
            ) from exc

        return output_path, {"engine": "flux-2-klein-4b-gguf-comfyui"}
