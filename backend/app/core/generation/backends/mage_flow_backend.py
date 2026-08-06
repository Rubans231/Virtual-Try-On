"""
Adapter around microsoft/Mage-Flow-Edit-Turbo
(https://huggingface.co/microsoft/Mage-Flow-Edit-Turbo), a 4B instruction-
based image-editing model released April 2026, after this codebase's other
generation backends were built.

Why this maps onto virtual try-on well: `MageFlowPipeline.edit()` accepts a
LIST of reference images per prompt for multi-image editing (e.g. "blend
the object from image 2 into image 1"). That's used here directly — no
inpainting mask, no ControlNet pose estimation, no separate garment-swap
workflow graph: the person photo and the garment photo go in together with
a text instruction, and the model does the compositing itself.

Trade-off worth knowing before enabling this in production: it runs in
bf16 (no GGUF-quantized build exists for this model as of writing), with
~18-20GB peak VRAM at 1024² per the model card's own benchmarks — heavier
than the existing GGUF-quantized Flux-2 Klein route. It's also
meaningfully faster per the same benchmarks (1.02s/edit vs several seconds
for the diffusion routes), so the trade is VRAM headroom for latency.

No separate model-download script exists for this backend, unlike the
Flux/ComfyUI route (app/core/scripts/launch_comfy.py) — that one's
necessary because ComfyUI needs individual weight files placed in specific
directories by hand. `MageFlowPipeline.from_pretrained(model_id)` below
downloads everything in one call (transformer + VAE + text encoder,
standard HF snapshot download), cached in the same `huggingface_cache`
Docker volume the SD1.5 pipeline already uses.

Not sharable with the Flux-2 route's VAE/text-encoder, in case that comes
up: different VAEs entirely (this model's own "Mage-VAE" vs Flux-2's, not
interchangeable — swapping VAEs across model families breaks generation),
and while both routes' text encoders happen to be Qwen3-based, Flux-2's
ComfyUI workflow uses plain Qwen3-4B (GGUF, loaded by ComfyUI's own node)
while this uses Qwen3-VL (a materially different architecture — adds a
whole vision encoder + cross-modal merger on top of the Qwen3 backbone,
not just a quantization of the same checkpoint), loaded via standard HF
transformers. Different weights, different formats, different runtimes.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import InferenceError, ModelLoadError


class _MageFlowPipelineHolder:
    """Lazily-loaded singleton, matching the pattern used by VTONPipeline
    and the SDXL example backend — load once, reuse across requests."""

    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.pipeline = None
        return cls._instance

    def load(self, model_id: str, text_encoder_quantization: str = "none"):
        if self.pipeline is not None:
            return
        import torch
        from mage_flow import MageFlowPipeline

        kwargs: Dict[str, Any] = {
            "device": "cuda" if torch.cuda.is_available() else "cpu"
        }

        if text_encoder_quantization in ("4bit", "8bit"):
            # NOT verified against mage_flow's actual from_pretrained signature —
            # I don't have access to browse its source from here. This is the
            # standard transformers/diffusers convention (a `quantization_config`
            # kwarg passed through to the text encoder's own from_pretrained),
            # but if mage_flow doesn't follow that convention this will raise
            # a TypeError, which we catch below and fail loudly with a clear
            # message rather than silently loading unquantized (that would
            # mean thinking you have VRAM headroom you don't actually have).
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=(text_encoder_quantization == "4bit"),
                    load_in_8bit=(text_encoder_quantization == "8bit"),
                    bnb_4bit_quant_type="nf4",
                    bnb_4bit_use_double_quant=True,
                    bnb_4bit_compute_dtype=torch.bfloat16,
                )
            except ImportError as exc:
                raise ModelLoadError(
                    "text_encoder_quantization requested but bitsandbytes isn't installed "
                    "(add it to Dockerfile.mageflow)",
                    cause=exc,
                )

            try:
                self.pipeline = MageFlowPipeline.from_pretrained(model_id, **kwargs)
            except TypeError as exc:
                raise ModelLoadError(
                    f"MageFlowPipeline.from_pretrained() didn't accept quantization_config "
                    f"as passed — this couldn't be verified against the actual mage_flow "
                    f"source from this environment. Check how its from_pretrained() "
                    f"constructs the text encoder and adjust this method to match. "
                    f"Original error: {exc}",
                    cause=exc,
                )
        else:
            self.pipeline = MageFlowPipeline.from_pretrained(model_id, **kwargs)

    def unload(self):
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


_holder = _MageFlowPipelineHolder()

#: Default instruction sent to the model. Kept short and literal —
#: Mage-Flow-Edit is trained on natural-language edit instructions, not
#: garment-swap-specific syntax, so this is a plain description of the task
#: rather than anything model-specific. Override per-request via
#: `run(..., prompt=...)` if you want to experiment with phrasing.
DEFAULT_TRYON_PROMPT = (
    "Replace the clothing worn by the person in the first image with the "
    "garment shown in the second image. Keep the person's face, body shape, "
    "pose, and background unchanged — only change the clothing."
)


class MageFlowEditBackend(ImageGenerationBackend):
    name = "mage_flow_edit"

    def __init__(self, model_id: str = "natalie5/Mage-Flow-Edit-Turbo") -> None:
        from app.core.config import settings

        self._model_id = model_id
        # "none" | "8bit" | "4bit" — see the module docstring above and
        # docs/generation_backends.md for the honest caveats on this.
        self._text_encoder_quantization = settings.MAGE_FLOW_TEXT_ENCODER_QUANTIZATION
        self._default_max_size = settings.MAGE_FLOW_MAX_SIZE

    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> Tuple[str, Dict[str, Any]]:
        try:
            _holder.load(
                self._model_id,
                text_encoder_quantization=self._text_encoder_quantization,
            )
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load Mage-Flow-Edit-Turbo: {exc}",
                backend=self.name,
                cause=exc,
            ) from exc

        prompt = kwargs.get("prompt", DEFAULT_TRYON_PROMPT)
        # Turbo variant is trained for 4 steps / cfg 1.0 — see the model
        # card's parameter table. Overridable per-request but changing
        # these away from the Turbo defaults will noticeably slow things
        # down without necessarily improving quality (Base/RL variants are
        # tuned for 20-30 steps; Turbo isn't).
        steps = kwargs.get("steps", 4)
        cfg = kwargs.get("cfg", 1.0)
        # Resolution is the safest, best-understood lever for fitting a
        # 12GB-class card — activation memory scales with this, independent
        # of any quantization. Try dropping this before reaching for
        # text_encoder_quantization above; it's guaranteed to work since
        # it's a documented parameter of edit() itself, not pipeline surgery.
        max_size = kwargs.get("max_size", self._default_max_size)

        try:
            results = _holder.pipeline.edit(
                [prompt],
                [[person_image_path, garment_image_path]],
                steps=steps,
                cfg=cfg,
                max_size=max_size,
            )
        except Exception as exc:
            raise InferenceError(
                f"Mage-Flow-Edit-Turbo inference failed: {exc}",
                backend=self.name,
                cause=exc,
            ) from exc

        if not results:
            raise InferenceError(
                "Mage-Flow-Edit-Turbo returned no output image", backend=self.name
            )

        output_path = person_image_path.rsplit(".", 1)[0] + "_mageflow_tryon.png"
        results[0].save(output_path)

        return output_path, {
            "engine": "mage-flow-edit-turbo",
            "model_id": self._model_id,
            "steps": steps,
            "cfg": cfg,
            "max_size": max_size,
            "text_encoder_quantization": self._text_encoder_quantization,
            "prompt": prompt,
        }

    def warmup(self) -> None:
        _holder.load(
            self._model_id, text_encoder_quantization=self._text_encoder_quantization
        )

    def shutdown(self) -> None:
        _holder.unload()
