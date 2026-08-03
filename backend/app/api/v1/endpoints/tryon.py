from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from enum import Enum
import shutil
import os
import uuid
from app.worker.vton_tasks import virtual_tryon_task
from app.worker.transformer_tasks import transformer_tryon_task
from app.worker.generation_tasks import run_generation_task, warmup_backend_task
from app.core.celery_app import celery_app
from app.core.generation import registry as generation_registry

router = APIRouter()

UPLOAD_DIR = "media/raw"
RESULTS_DIR = "media/results"

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


class TryOnMode(str, Enum):
    inpainting = "inpainting"
    transformer = "transformer"
    mage_flow_edit = "mage_flow_edit"


# Maps each mode to the queue its backend actually loads its model into.
# Needed so /backends/{name}/load dispatches the warmup to the RIGHT
# worker process — loading "inpainting" on the wrong queue would just
# load it into a worker that's never asked to generate with it.
_MODE_QUEUES = {
    TryOnMode.inpainting: "gpu-inpainting",
    TryOnMode.transformer: "gpu-transformer",
    TryOnMode.mage_flow_edit: "gpu-mageflow",
}

_MODE_DESCRIPTIONS = {
    TryOnMode.inpainting: "Stable Diffusion 1.5 + DensePose + IP-Adapter",
    TryOnMode.transformer: "Flux 2 Klein 4B (GGUF, via ComfyUI)",
    TryOnMode.mage_flow_edit: "Mage-Flow-Edit-Turbo — multi-image instruction editing",
}


@router.get("/backends")
def list_backends():
    """
    Available generation backends, for a frontend model picker. Loading is
    lazy by default (see ImageGenerationBackend — nothing eagerly loads a
    model at container boot); this just lists what's registered+enabled,
    it doesn't tell you what's currently resident in VRAM on any given
    worker — there's no cross-process way to know that without the worker
    reporting it back, which isn't wired up. Call POST /backends/{name}/load
    to explicitly trigger loading ahead of the first real request.
    """
    enabled = set(generation_registry.available_backends())
    return {
        "backends": [
            {
                "name": mode.value,
                "description": _MODE_DESCRIPTIONS[mode],
                "enabled": mode.value in enabled,
            }
            for mode in TryOnMode
        ]
    }


@router.post("/backends/{mode}/load")
def load_backend(mode: TryOnMode):
    """
    Explicitly warm up a backend's model — dispatches to the queue that
    backend's dedicated worker consumes, so it loads into the right
    process. Returns a task_id; poll it the same way as a try-on task via
    GET /status/{task_id}. This is what "choose a model on the frontend,
    then it loads" should call before the user's first generation request.
    """
    if mode.value not in generation_registry.available_backends():
        raise HTTPException(
            status_code=400,
            detail=f"'{mode.value}' isn't enabled (check GENERATION_BACKENDS_ENABLED)",
        )

    task = warmup_backend_task.apply_async(args=[mode.value], queue=_MODE_QUEUES[mode])
    return {"task_id": task.id, "backend": mode.value}


@router.post("/")
async def tryon(
    person_image: UploadFile = File(...),
    garment_id: str = Form(...),
    mode: TryOnMode = Form(TryOnMode.inpainting),
):
    """
    Trigger a Virtual Try-On task.

    - **mode=inpainting** (default): SD 1.5 + DensePose + IP-Adapter pipeline.
      Runs inside the `worker-inpainting` container which has a GPU.
    - **mode=transformer**: Flux 2 Klein 4B via ComfyUI.
      Dispatched to `worker-transformer`, which calls the `comfyui` container.
    - **mode=mage_flow_edit**: microsoft/Mage-Flow-Edit-Turbo multi-image
      instruction editing. Dispatched to `worker-mageflow` — requires the
      `mageflow` Compose profile and "mage_flow_edit" in
      GENERATION_BACKENDS_ENABLED (not on by default; see
      docs/generation_backends.md for the VRAM trade-off before enabling).
    """
    if person_image.content_type not in ["image/jpeg", "image/png", "image/webp"]:
        raise HTTPException(status_code=400, detail="Invalid image type")

    # Save Person Image
    task_uuid = uuid.uuid4()
    task_id = str(task_uuid)
    ext = person_image.filename.split(".")[-1]

    person_filename = f"{task_id}_person.{ext}"
    person_path = os.path.join(UPLOAD_DIR, person_filename).replace("\\", "/")

    output_filename = f"{task_id}_tryon.png"
    output_path = os.path.join(RESULTS_DIR, output_filename).replace("\\", "/")

    try:
        with open(person_path, "wb") as buffer:
            shutil.copyfileobj(person_image.file, buffer)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Could not save file: {str(e)}")

    # Dispatch to the appropriate queue / worker
    if mode == TryOnMode.transformer:
        task = transformer_tryon_task.apply_async(
            args=[person_path, garment_id, output_path],
            queue="gpu-transformer",
        )
    elif mode == TryOnMode.mage_flow_edit:
        task = run_generation_task.apply_async(
            args=["mage_flow_edit", person_path, garment_id, output_path],
            queue="gpu-mageflow",
        )
    else:
        task = virtual_tryon_task.apply_async(
            args=[person_path, garment_id, output_path],
            queue="gpu-inpainting",
        )

    return {
        "message": "Try-On process started",
        "task_id": task.id,
        "mode": mode,
        "result_path_placeholder": output_path,
    }


@router.get("/status/{task_id}")
def get_tryon_status(task_id: str):
    task_result = celery_app.AsyncResult(task_id)
    return {
        "task_id": task_id,
        "status": task_result.status,
        "result": task_result.result,
    }
