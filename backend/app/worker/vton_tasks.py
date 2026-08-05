from app.core.celery_app import celery_app

from app.worker.generation_tasks import run_generation_task


@celery_app.task(name="app.worker.vton_tasks.virtual_tryon_task")
def virtual_tryon_task(person_image_path: str, garment_id: str, output_path: str):
    """
    Backward-compatible entry point for the SD 1.5 + DensePose + IP-Adapter
    inpainting backend.

    Kept as its own task — same name (`app.worker.vton_tasks.virtual_tryon_task`),
    same `gpu-inpainting` queue — so nothing dispatching this task by name
    breaks. Internally it now just delegates to the generic generation task
    with backend="inpainting"; the actual inference logic still lives in
    `app.core.vton_pipeline`, untouched.
    """
    return run_generation_task("inpainting", person_image_path, garment_id, output_path)
