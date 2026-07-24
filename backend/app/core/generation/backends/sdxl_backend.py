"""
SDXL inpainting backend — a worked example of adding a brand-new local
generation provider on top of the `ImageGenerationBackend` interface.

This is a REFERENCE IMPLEMENTATION, not a benchmarked production path: it
follows the same masking approach as the existing inpainting backend
(`app.core.vton_pipeline`) but swaps in an SDXL inpainting checkpoint + the
SDXL IP-Adapter for garment conditioning. Treat the model IDs, scales, and
step counts as a reasonable starting point to tune, not settled defaults.

Enable it by adding "sdxl" to GENERATION_BACKENDS_ENABLED and dispatching
via the generic task, e.g.:

    run_generation_task.apply_async(
        args=["sdxl", person_path, garment_id, output_path],
        queue="gpu-inpainting",  # or a dedicated "gpu-sdxl" queue — see
                                 # docs/generation_backends.md
    )

See docs/generation_backends.md for the full walkthrough of how this file
was added.
"""

from __future__ import annotations

import gc
import io
from typing import Any

from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import InferenceError, ModelLoadError


class _SDXLPipelineHolder:
    """Lazily-loaded singleton, mirroring the pattern used by VTONPipeline."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.pipeline = None
            cls._instance.mask_session = None
            cls._instance.device = None
        return cls._instance

    def load(self):
        if self.pipeline is not None:
            return

        import torch
        from diffusers import AutoPipelineForInpainting

        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        self.pipeline = AutoPipelineForInpainting.from_pretrained(
            "diffusers/stable-diffusion-xl-1.0-inpainting-0.1",
            torch_dtype=torch.float16 if self.device == "cuda" else torch.float32,
            variant="fp16" if self.device == "cuda" else None,
        )
        self.pipeline.load_ip_adapter(
            "h94/IP-Adapter",
            subfolder="sdxl_models",
            weight_name="ip-adapter-plus_sdxl_vit-h.safetensors",
        )
        self.pipeline.set_ip_adapter_scale(0.8)
        self.pipeline.enable_vae_tiling()
        self.pipeline.enable_model_cpu_offload()

        if self.mask_session is None:
            from rembg import new_session

            self.mask_session = new_session("u2net_cloth_seg")

    def unload(self):
        import gc as _gc

        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        if self.mask_session is not None:
            del self.mask_session
            self.mask_session = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        _gc.collect()


_holder = _SDXLPipelineHolder()


class SDXLBackend(ImageGenerationBackend):
    name = "sdxl"

    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> tuple[str, dict[str, Any]]:
        try:
            from PIL import Image
            from rembg import remove

            _holder.load()
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load SDXL pipeline: {exc}", backend=self.name, cause=exc
            ) from exc

        try:
            person_img = (
                Image.open(person_image_path).convert("RGB").resize((1024, 1024))
            )
            garment_img = (
                Image.open(garment_image_path).convert("RGB").resize((1024, 1024))
            )

            buf = io.BytesIO()
            person_img.save(buf, format="PNG")
            mask_bytes = remove(buf.getvalue(), session=_holder.mask_session)
            mask_img = Image.open(io.BytesIO(mask_bytes)).split()[-1]

            result = _holder.pipeline(
                prompt="model wearing this garment, best quality, photorealistic",
                negative_prompt="low-resolution, bad anatomy, worst quality",
                image=person_img,
                mask_image=mask_img,
                ip_adapter_image=garment_img,
                guidance_scale=7.0,
                num_inference_steps=30,
            ).images[0]

            output_path = person_image_path.rsplit(".", 1)[0] + "_sdxl_tryon.png"
            result.save(output_path)
        except Exception as exc:
            raise InferenceError(
                f"SDXL inference failed: {exc}", backend=self.name, cause=exc
            ) from exc
        finally:
            gc.collect()

        return output_path, {"engine": "sdxl-1.0-inpainting-ipadapter"}

    def shutdown(self) -> None:
        _holder.unload()
