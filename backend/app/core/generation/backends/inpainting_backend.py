"""
Adapter around the existing Stable Diffusion 1.5 + DensePose ControlNet +
IP-Adapter pipeline (`app.core.vton_pipeline.vton_pipeline`).

This is deliberately a thin wrapper, not a reimplementation: the pipeline's
model-loading, masking, and inference logic in `vton_pipeline.py` is
untouched. All this class does is satisfy `ImageGenerationBackend` so the
rest of the app can call it through the interface instead of importing the
concrete singleton directly.
"""

from __future__ import annotations

from typing import Any

from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import InferenceError, ModelLoadError


class InpaintingBackend(ImageGenerationBackend):
    name = "inpainting"

    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> tuple[str, dict[str, Any]]:
        # Lazy import — keeps torch/diffusers/detectron2 out of any process
        # that never runs this backend (mirrors the existing pattern that
        # was previously inline in app.worker.vton_tasks).
        try:
            from app.core.vton_pipeline import vton_pipeline
        except Exception as exc:
            raise ModelLoadError(
                f"Could not import the inpainting pipeline: {exc}",
                backend=self.name,
                cause=exc,
            ) from exc

        try:
            output_path = vton_pipeline.run(person_image_path, garment_image_path)
        except Exception as exc:
            raise InferenceError(
                f"Inpainting inference failed: {exc}", backend=self.name, cause=exc
            ) from exc

        return output_path, {"engine": "stable-diffusion-1.5-controlnet-ipadapter"}

    def warmup(self) -> None:
        from app.core.vton_pipeline import vton_pipeline

        vton_pipeline.load_model()

    def shutdown(self) -> None:
        from app.core.vton_pipeline import vton_pipeline

        vton_pipeline.unload_model()
