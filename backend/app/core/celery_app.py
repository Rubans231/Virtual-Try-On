from celery import Celery
from celery.signals import after_setup_logger, after_setup_task_logger

from app.core.config import settings
from app.core.logging_config import setup_logging

celery_app = Celery(
    "worker",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=[
        'app.worker.tasks',
        'app.worker.vton_tasks',
        'app.worker.transformer_tasks',
        'app.worker.generation_tasks',
    ]
)


# Apply the same structured logging format (text/json, per settings.LOG_FORMAT)
# inside worker processes that main.py applies in the API process.
@after_setup_logger.connect
@after_setup_task_logger.connect
def _configure_worker_logging(*args, **kwargs):
    setup_logging(force=True)


celery_app.conf.task_routes = {
    # Both of these are lightweight (rembg + Gemini API — no GPU, no torch)
    # and every generation route depends on them, so they get their own
    # always-on queue/worker instead of riding along with the GPU-gated
    # inpainting worker. See worker-preprocessing in docker-compose.yml —
    # it has no `profiles:` key, so it starts regardless of which
    # generation profile (inpainting / transformer / both) you enable.
    "app.worker.tasks.remove_background_task":                  {"queue": "preprocessing"},
    "app.worker.tasks.extract_metadata_task":                   {"queue": "preprocessing"},
    "app.worker.vton_tasks.virtual_tryon_task":                 {"queue": "gpu-inpainting"},
    "app.worker.transformer_tasks.transformer_tryon_task":      {"queue": "gpu-transformer"},
    # Fallback default for the generic task if a caller dispatches it without
    # an explicit `queue=` kwarg. Callers targeting a specific backend's
    # dedicated GPU worker should still pass `queue=` explicitly — see
    # docs/generation_backends.md.
    "app.worker.generation_tasks.run_generation_task":          {"queue": "gpu-inpainting"},
}

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="UTC",
    enable_utc=True,
    task_queues={
        # Inpainting mode: SD 1.5 + DensePose + IP-Adapter (GPU required in worker)
        "gpu-inpainting": {"exchange": "gpu-inpainting", "routing_key": "gpu-inpainting"},
        # Transformer mode: Flux 2 via ComfyUI (worker has no GPU; ComfyUI container does)
        "gpu-transformer": {"exchange": "gpu-transformer", "routing_key": "gpu-transformer"},
        # Mage-Flow-Edit-Turbo mode: multi-image instruction editing (see
        # app.core.generation.backends.mage_flow_backend). Dispatched via
        # the generic run_generation_task, not a dedicated task module —
        # callers pass queue="gpu-mageflow" explicitly at dispatch time.
        "gpu-mageflow": {"exchange": "gpu-mageflow", "routing_key": "gpu-mageflow"},
        # Background removal + metadata captioning — CPU-only, always-on,
        # not gated behind either generation profile.
        "preprocessing": {"exchange": "preprocessing", "routing_key": "preprocessing"},
    },
    # Config for Long-Running Tasks (VTON ~15 mins)
    broker_heartbeat=0,              # Disable heartbeat to prevent timeouts during blocking inference
    broker_connection_timeout=3600,  # Allow long connection survival
    worker_prefetch_multiplier=1,    # One task at a time (don't hoard)
    task_acks_late=True,             # Ack only after task is done
    task_track_started=True,         # Track 'STARTED' state
    task_reject_on_worker_lost=True  # Re-queue if worker hard crashes
)
