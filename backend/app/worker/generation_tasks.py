"""
Generic Celery entry point for ANY registered image-generation backend.

New backends (SDXL, Krea, future APIs) should be dispatched through this
task rather than getting their own bespoke Celery task — register the
backend in `app.core.generation.registry`, then call:

    run_generation_task.apply_async(
        args=[backend_name, person_image_path, garment_id, output_path],
        queue="whatever-queue-that-backend's-worker-consumes",
    )

The two legacy tasks (`app.worker.vton_tasks.virtual_tryon_task` and
`app.worker.transformer_tasks.transformer_tryon_task`) are kept — same
names, same queues — for backward compatibility, and now both delegate to
this same code path internally. See docs/generation_backends.md.
"""

from __future__ import annotations
from app.core.celery_app import celery_app

import logging
import os
import shutil
from uuid import UUID

from app.core.generation.exceptions import GenerationError
from app.core.generation.registry import get_backend
from app.db.session import SessionLocal
from app.models.garment import Garment

logger = logging.getLogger("vton.worker")


@celery_app.task(name="app.worker.generation_tasks.warmup_backend_task")
def warmup_backend_task(backend_name: str):
    """
    Explicitly loads a backend's model into the worker process that runs
    this task — used by the "choose a model from the frontend, then load
    it" flow (see app/api/v1/endpoints/tryon.py's /backends endpoints).
    Nothing calls this automatically; without it, a backend's first
    warmup() call still only happens lazily on the first real generation
    request, same as before this task existed.
    """
    try:
        backend = get_backend(backend_name)
        backend.warmup()
        return {"status": "loaded", "backend": backend_name}
    except GenerationError as exc:
        logger.error(
            "task.warmup_failed", extra={"backend": backend_name, "error": str(exc)}
        )
        return {"status": "failed", "error": str(exc), "backend": backend_name}
    except Exception as exc:  # noqa: BLE001
        logger.exception(
            "task.warmup_unexpected_error", extra={"backend": backend_name}
        )
        return {"status": "failed", "error": str(exc), "backend": backend_name}


@celery_app.task(name="app.worker.generation_tasks.run_generation_task")
def run_generation_task(
    backend_name: str, person_image_path: str, garment_id: str, output_path: str
):
    """
    1. Fetch the garment's processed_image_path from the DB.
    2. Run the named backend through the ImageGenerationBackend interface.
    3. Move the result to `output_path` if the backend saved elsewhere.

    Returns the same `{"status", "result_path"}` / `{"status", "error"}`
    shape the original per-backend tasks returned, with a few additive
    fields (`backend`, `duration_seconds`) that existing consumers doing
    plain dict lookups by key are unaffected by.
    """
    try:
        db = SessionLocal()
        try:
            garment = db.query(Garment).filter(Garment.id == UUID(garment_id)).first()
        finally:
            db.close()

        if not garment or not garment.processed_image_path:
            return {
                "status": "failed",
                "error": "Garment not found or not processed",
                "backend": backend_name,
            }

        garment_path = garment.processed_image_path.replace("\\", "/")

        backend = get_backend(backend_name)
        result = backend.run(person_image_path, garment_path)

        if result.output_path != output_path and os.path.exists(result.output_path):
            shutil.move(result.output_path, output_path)

        return {
            "status": "completed",
            "result_path": output_path,
            "backend": result.backend,
            "duration_seconds": result.duration_seconds,
        }

    except GenerationError as exc:
        logger.error(
            "task.generation_failed",
            extra={
                "backend": backend_name,
                "garment_id": garment_id,
                "error": str(exc),
            },
        )
        return {"status": "failed", "error": str(exc), "backend": backend_name}

    except Exception as exc:  # noqa: BLE001 - final safety net, never crash the worker
        logger.exception(
            "task.unexpected_error",
            extra={"backend": backend_name, "garment_id": garment_id},
        )
        return {"status": "failed", "error": str(exc), "backend": backend_name}
