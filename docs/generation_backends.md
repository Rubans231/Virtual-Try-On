# Image Generation Backends

The try-on generation step is behind a single interface, `ImageGenerationBackend`
(`backend/app/core/generation/base.py`). Everything else in the app — API
routes, Celery tasks — talks to backends only through this interface and the
registry (`backend/app/core/generation/registry.py`). No caller imports a
concrete backend class directly.

```
app/core/generation/
  base.py          ImageGenerationBackend interface + GenerationResult
  exceptions.py    GenerationError hierarchy
  registry.py       name -> backend, config-driven, lazy-imported
  backends/
    inpainting_backend.py        wraps the existing SD1.5+DensePose+IP-Adapter pipeline
    flux_transformer_backend.py  wraps the existing Flux 2 / ComfyUI HTTP client
    sdxl_backend.py               worked example of a new local backend
    krea_backend.py               template for a new hosted-API backend
```

## What stayed exactly the same

- `POST /api/v1/tryon` with `mode=inpainting` / `mode=transformer` — unchanged request/response shape.
- Celery task names `app.worker.vton_tasks.virtual_tryon_task` and
  `app.worker.transformer_tasks.transformer_tryon_task`, and their queues
  (`gpu-inpainting`, `gpu-transformer`) — unchanged, so any code dispatching
  these by name still works.
- The actual inference code in `vton_pipeline.py` and `comfyui_pipeline.py` —
  untouched. The two tasks above now just delegate to it through a thin
  adapter class.

## What's new

- `ImageGenerationBackend.run()` is a template method: every backend gets
  input validation, `perf_counter()` timing, structured start/success/failure
  log events, and normalized `GenerationError` exceptions automatically — a
  new backend can't forget to add these because there's nowhere to add them;
  you only implement `_generate()`.
- A generic Celery task, `app.worker.generation_tasks.run_generation_task`,
  that any backend (present or future) can be dispatched through:

  ```python
  run_generation_task.apply_async(
      args=["sdxl", person_image_path, garment_id, output_path],
      queue="gpu-inpainting",  # or a dedicated queue for that backend's worker
  )
  ```

- `settings.DEFAULT_GENERATION_BACKEND` and `settings.GENERATION_BACKENDS_ENABLED`
  in `config.py` — config controls which backends are active, without code changes.
- Structured logging (`app/core/logging_config.py`), shared by the API
  process and Celery workers, toggled via `LOG_FORMAT=json` / `LOG_LEVEL`.

## Adding a new backend (e.g. Krea, or anything else)

1. **Implement the interface.** Create `app/core/generation/backends/your_backend.py`:

   ```python
   from app.core.generation.base import ImageGenerationBackend

   class YourBackend(ImageGenerationBackend):
       name = "your_backend"

       def _generate(self, person_image_path, garment_image_path, **kwargs):
           # ... do the work, e.g. call an API or run a local model ...
           return output_path, {"engine": "whatever you want to note"}
   ```

   Raise `ModelLoadError` for setup failures (missing weights, unreachable
   API) and `InferenceError` for failures during generation itself — both
   live in `app/core/generation/exceptions.py`. Anything else you raise gets
   caught and wrapped into `InferenceError` automatically by `run()`, so it's
   safe either way, but raising the specific type gives callers better
   information.

2. **Register it** in `registry.py`:

   ```python
   _BACKEND_PATHS["your_backend"] = "app.core.generation.backends.your_backend:YourBackend"
   ```

   (Or call `register_backend()` at runtime from a plugin module, if you'd
   rather not edit this file directly.)

3. **Enable it** by adding its name to `GENERATION_BACKENDS_ENABLED` in your
   `.env` (or leave the setting empty to enable everything registered).

4. **Decide how it's triggered:**
   - If it needs its own GPU worker (like the `comfyui` service does for
     Flux), add a Celery queue in `celery_app.py`'s `task_queues`, and a
     corresponding `worker-your-backend` service in `docker-compose.yml`
     (`profiles: [your_backend]`, similar to `worker-transformer`).
   - Dispatch it via the generic task shown above, targeting that queue.
   - If you also want it exposed as a public `mode=` option on
     `POST /tryon`, add a value to the `TryOnMode` enum in
     `app/api/v1/endpoints/tryon.py` and one `if/elif` branch — that's the
     only place the public API needs to change.

5. **Write tests.** See `backend/tests/` — `test_generation_registry.py` and
   `test_generation_base.py` show the pattern: a fake backend that
   implements only `_generate()`, exercised through the real `run()` template
   method, with no GPU or network required.

## Reference examples in this repo

- **`mage_flow_backend.py`** — a complete, real backend around
  [microsoft/Mage-Flow-Edit-Turbo](https://huggingface.co/microsoft/Mage-Flow-Edit-Turbo)
  (released April 2026), a 4B instruction-based image editor. Unlike the
  other two routes, it doesn't need a mask, pose estimation, or a
  ComfyUI workflow graph — its `edit()` API takes a *list* of reference
  images per prompt, so the person photo and garment photo go in together
  with a text instruction and the model composites them directly. Runs in
  bf16 (~18-20GB peak VRAM at 1024² per the model card — no quantized
  build exists yet), on its own dedicated image (`Dockerfile.mageflow`,
  `mageflow` Compose profile) since it needs a much newer torch/CUDA stack
  than the other routes. Not in `GENERATION_BACKENDS_ENABLED` by default —
  opt in once you've confirmed VRAM headroom.
- **`sdxl_backend.py`** — a worked example of adding a new *local*
  backend (not benchmarked, clearly marked as a reference).
- **`krea_backend.py`** — a template for a new *hosted API* backend. Left
  intentionally unimplemented (raises on use) because I don't have a
  verified current Krea API contract to build against — filling in
  `_call_api()` against their real docs is the only step left.
