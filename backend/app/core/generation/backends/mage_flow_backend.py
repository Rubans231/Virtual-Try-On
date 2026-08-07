"""
Adapter around microsoft/Mage-Flow-Edit-Turbo. Text encoder and transformer
are never resident on the GPU at the same time (accelerate cpu_offload_with_hook
chain) to fit the ~18-20GB combined bf16 footprint on smaller GPUs; VAE stays
resident throughout since it's small and needed at both ends of generation.
"""

from __future__ import annotations

import os
from typing import Any, Dict, Tuple
from PIL import Image

from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import InferenceError, ModelLoadError


class _MageFlowPipelineHolder:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.pipeline = None
            cls._instance._offload_hook = None
        return cls._instance

    def load(self, model_id: str):
        if self.pipeline is not None:
            return

        import torch
        from mage_flow import MageFlowPipeline
        from mage_flow.models.mage_flow import MageFlowModel

        try:
            from app.core.config import settings

            device = "cuda" if torch.cuda.is_available() else "cpu"

            # mage_flow's load_from_repo() does `model.to(device)` on the
            # WHOLE model (transformer + txt_enc + vae) BEFORE any dtype
            # downcast runs. Whatever dtype load_text_enc() actually built
            # the ~4B-param Qwen3-VL text encoder in is what gets
            # materialized on the GPU at that instant. We can't pass a
            # dtype/quantization_config through MageFlowPipeline.from_pretrained
            # (it only accepts repo_dir + device), so we monkey-patch
            # load_text_enc() to (a) force-cast to bf16 immediately after
            # construction, on CPU, before model.to(device) ever runs, and
            # (b) optionally load it in 8-bit via bitsandbytes when
            # MAGE_FLOW_TEXT_ENCODER_QUANTIZATION is set - this setting
            # already existed in config but was never wired to anything.
            quant_mode = getattr(
                settings, "MAGE_FLOW_TEXT_ENCODER_QUANTIZATION", "none"
            )
            _orig_load_text_enc = MageFlowModel.load_text_enc

            def _patched_load_text_enc(self):
                from mage_flow.models.modules.text_encoder import TextEncoder

                hf_kwargs = {}
                if quant_mode == "8bit":
                    from transformers import BitsAndBytesConfig

                    # 8bit + quantization_config together raise in transformers,
                    # so drop torch_dtype and let bnb pick the compute dtype.
                    hf_kwargs["quantization_config"] = BitsAndBytesConfig(
                        load_in_8bit=True
                    )
                else:
                    hf_kwargs["torch_dtype"] = torch.bfloat16

                txt_enc = TextEncoder(
                    model_name=self.config.txt_enc_path,
                    version=self.config.txt_enc_path,
                    tokenizer_max_length=self.config.txt_max_length,
                    prompt_template=None,
                    dit_structure=self.config.model_structure,
                    use_packed_text_infer=self.config.packing,
                    attn_type=getattr(self.config, "attn_type", "flash2"),
                    **hf_kwargs,
                )
                if quant_mode != "8bit":
                    # Belt-and-suspenders: force bf16 now, on CPU, in case the
                    # deprecated torch_dtype kwarg silently no-ops on this
                    # transformers version (see the "torch_dtype is deprecated"
                    # warning in the worker logs) - BEFORE load_from_repo()'s
                    # later model.to(device) sweeps this module onto the GPU
                    # in whatever dtype it actually landed in.
                    txt_enc.to(dtype=torch.bfloat16)
                return txt_enc

            MageFlowModel.load_text_enc = _patched_load_text_enc

            # load_from_repo() (called inside from_pretrained, before we get
            # control back) does `model.to(device)` on the WHOLE model as its
            # very first placement step - that alone tries to move ~18GB
            # (transformer + txt_enc + vae) onto the GPU at once and OOMs
            # right there, before our staged cpu_offload_with_hook code below
            # ever runs. Neutralize just that one call: make MageFlowModel.to
            # a no-op for the duration of from_pretrained(). The subsequent
            # lines in load_from_repo (`model.transformer.to(torch.bfloat16)`,
            # `model.txt_enc.to(torch.bfloat16)`, `model.vae.to(torch.bfloat16)`)
            # call .to() on the submodules directly, not on MageFlowModel, so
            # they're untouched by this patch - we still get everything
            # correctly cast to bf16, just while it's sitting on CPU.
            _orig_model_to = MageFlowModel.to
            MageFlowModel.to = lambda self, *a, **kw: self

            try:
                # Instantiate directly on target device to avoid CPU RAM spike (Exit 137)
                self.pipeline = MageFlowPipeline.from_pretrained(
                    model_id,
                    device=device,
                )
            finally:
                MageFlowModel.load_text_enc = _orig_load_text_enc
                MageFlowModel.to = _orig_model_to

            # NOTE: everything below this point used to check hasattr() on
            # self.pipeline for "text_encoder" / "transformer" / "vae" /
            # "enable_model_cpu_offload". MageFlowPipeline.__init__ only sets
            # self.model and self.device (see mage_flow/pipeline.py:647-649) -
            # none of those attributes exist on the pipeline object, so every
            # hasattr() below was silently False and this entire block never
            # executed, on any prior version of this file. The real
            # submodules live at self.pipeline.model.{txt_enc,transformer,vae}.
            model = self.pipeline.model

            if device == "cuda" and torch.cuda.is_available():
                # Real submodules: transformer ~8.2GB bf16, txt_enc (Qwen3-VL-4B)
                # ~8GB bf16, vae small. load_from_repo() already moved
                # everything onto the GPU simultaneously (~18GB total) which
                # is why this OOM'd on an 11.6GB card. generate_edits() only
                # uses txt_enc + vae before the denoise loop (screen_edit,
                # reference-image VAE encode, prompt encode) and only uses
                # transformer + vae during/after the loop - txt_enc and
                # transformer are never needed on-device at the same time.
                # Keep vae resident (cheap, needed at both ends) and let
                # accelerate swap txt_enc <-> transformer on demand, evicting
                # whichever one isn't currently in use.
                if model.vae is not None:
                    model.vae.to(device)

                # Use resilient import for cpu_offload_with_hook across accelerate versions
                try:
                    from accelerate.hooks import cpu_offload_with_hook
                except ImportError:
                    try:
                        from accelerate.hooks.model_hooks import cpu_offload_with_hook
                    except ImportError:
                        from accelerate import cpu_offload_with_hook

                _, txt_enc_hook = cpu_offload_with_hook(model.txt_enc, device)
                cpu_offload_with_hook(
                    model.transformer, device, prev_module_hook=txt_enc_hook
                )
                # Keep a reference so the hook (and the offload behavior it
                # implements) isn't garbage-collected once load() returns.
                self._offload_hook = txt_enc_hook

                # Caveat: model.txt_enc.screen_edit(...) is called directly
                # inside generate_edits() (not via forward()/__call__), so
                # accelerate's forward-pre-hook - which only fires on
                # __call__ - won't onload txt_enc for that specific call.
                # It'll run on whatever device txt_enc is currently sitting
                # on (CPU right after cpu_offload_with_hook attaches, since
                # that call doesn't move it to GPU either - onload is lazy,
                # triggered by the first real forward() call). That's
                # correct but slower for that one safety-screening step;
                # the actual prompt-embedding forward call right after it
                # does go through __call__ and onloads normally.
            else:
                model.transformer.to(device)
                model.txt_enc.to(device)
                if model.vae is not None:
                    model.vae.to(device)

        except Exception as exc:
            raise ModelLoadError(
                f"MageFlowPipeline.from_pretrained() failed: {exc}",
                cause=exc,
            ) from exc

    def generate(
        self,
        prompt: str,
        image_inputs: list,
        steps: int = 4,
        cfg: float = 1.0,
        max_size: int = 768,
    ):
        # text_encoder/transformer/vae are bf16 (mage_flow's own load path
        # casts all three). No manual autocast here - the previous fp32-VAE
        # comment described a code path that, it turns out, never actually
        # executed (see the hasattr note in load()). txt_enc and transformer
        # residency is now managed by the cpu_offload_with_hook chain set up
        # in load(): calling .edit() triggers txt_enc's forward first
        # (onloads it), then transformer's forward (evicts txt_enc, onloads
        # transformer) - this call doesn't need to know about any of that.
        return self.pipeline.edit(
            [prompt],
            image_inputs,
            steps=steps,
            cfg=cfg,
            max_size=max_size,
        )

    def unload(self):
        if self.pipeline is not None:
            del self.pipeline
            self.pipeline = None
        self._offload_hook = None
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass


_holder = _MageFlowPipelineHolder()

DEFAULT_TRYON_PROMPT = (
    "Replace the clothing worn by the person in the first image with the "
    "garment shown in the second image. Keep the person's face, body shape, "
    "pose, and background unchanged — only change the clothing."
)


class MageFlowEditBackend(ImageGenerationBackend):
    name = "mage_flow_edit"

    def __init__(
        self, model_id: str = "mage-flow-community/Mage-Flow-Edit-Turbo"
    ) -> None:

        from app.core.config import settings

        self._model_id = model_id
        self._default_max_size = settings.MAGE_FLOW_MAX_SIZE

    def _generate(
        self, person_image_path: str, garment_image_path: str, **kwargs: Any
    ) -> Tuple[str, Dict[str, Any]]:
        try:
            _holder.load(self._model_id)
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load Mage-Flow-Edit-Turbo: {exc}",
                backend=self.name,
                cause=exc,
            ) from exc

        prompt = kwargs.get("prompt", DEFAULT_TRYON_PROMPT)
        steps = kwargs.get("steps", 4)
        cfg = kwargs.get("cfg", 1.0)
        max_size = kwargs.get("max_size", self._default_max_size)

        try:
            results = _holder.generate(
                prompt=prompt,
                image_inputs=[[person_image_path, garment_image_path]],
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

        output_img = results[0]

        if kwargs.get("restore_original_resolution", False):
            with Image.open(person_image_path) as orig_img:
                output_img = output_img.resize(orig_img.size, Image.Resampling.LANCZOS)

        output_path = person_image_path.rsplit(".", 1)[0] + "_mageflow_tryon.png"
        output_img.save(output_path)

        return output_path, {
            "engine": "mage-flow-edit-turbo",
            "model_id": self._model_id,
            "steps": steps,
            "cfg": cfg,
            "max_size": max_size,
            "prompt": prompt,
        }

    def warmup(self) -> None:
        _holder.load(self._model_id)

    def shutdown(self) -> None:
        _holder.unload()
