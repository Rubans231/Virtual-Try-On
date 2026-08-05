from app.core.celery_app import celery_app

from app.worker.generation_tasks import run_generation_task


@celery_app.task(name="app.worker.transformer_tasks.transformer_tryon_task")
def transformer_tryon_task(person_image_path: str, garment_id: str, output_path: str):
    """
    Backward-compatible entry point for the Flux 2 Klein (ComfyUI) backend.

    Kept as its own task — same name (`app.worker.transformer_tasks.transformer_tryon_task`),
    same `gpu-transformer` queue — so nothing dispatching this task by name
    breaks. Internally it now just delegates to the generic generation task
    with backend="flux_transformer"; the actual ComfyUI HTTP client still
    lives in `app.core.comfyui_pipeline`, untouched.
    """
    return run_generation_task(
        "flux_transformer", person_image_path, garment_id, output_path
    )
