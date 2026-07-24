"""
Pulls the Flux-2 cloth-swap workflow's model files — base UNET, CLIP text
encoder, VAE, and the cloth-swap LoRA — from Hugging Face Hub into
`backend/app/core/weights/`. That directory is bind-mounted into the
`comfyui` container at `models/unet`, `models/clip`, `models/vae`, AND
`models/loras` simultaneously (see docker-compose.yml — all four mount the
same host folder), so a file placed here is visible to ComfyUI regardless
of which loader node references it.

Run manually:
    python -m app.core.scripts.download_models
    python -m app.core.scripts.download_models --force   # redownload even if present

Or automatically: the `model-downloader` one-off service in
docker-compose.yml runs this before `comfyui` starts, whenever the
`transformer` profile is active (`depends_on: model-downloader: condition:
service_completed_successfully`). It's a no-op after the first successful
run — files already present are skipped, so restarting the stack doesn't
redownload anything (this is the fix for models "downloading over and
over": that was happening because nothing was cached, not because this
script re-runs unnecessarily).

IMPORTANT — verify this against your actual repo before relying on it:
I (the assistant that wrote this) could not independently confirm the exact
file listing of https://huggingface.co/Rupz25/vton-cloth-swap-lora — I
don't have a way to browse it from here. What I DID verify directly is the
4 filenames workflow_api.json's loader nodes actually reference
(CLIPLoaderGGUF / UnetLoaderGGUF / LoraLoaderModelOnly / VAELoader) — those
are what's in EXPECTED_FILES below. This script lists whatever's really in
the repo at runtime and matches by filename; if the repo hosts these under
different names, the script will tell you exactly what it found vs. what it
expected, and you fix EXPECTED_FILES to match — the download logic itself
doesn't need to change.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Dict, List, TypedDict

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-8s | %(message)s"
)
logger = logging.getLogger("model_downloader")

# backend/app/core/scripts/download_models.py -> parents[1] = backend/app/core
WEIGHTS_DIR = Path(__file__).resolve().parents[1] / "weights"

REPO_ID = "Rupz25/vton-cloth-swap-lora"


class ExpectedFile(TypedDict):
    repo_filename: str  # filename to look for inside REPO_ID
    local_filename: str  # filename ComfyUI's workflow_api.json actually references


# Verified directly from workflow_api.json's loader nodes — see the module
# docstring above for what wasn't independently verifiable (the repo side).
EXPECTED_FILES: List[ExpectedFile] = [
    {
        "repo_filename": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
        "local_filename": "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
    },
    {
        "repo_filename": "flux-2-klein-4b-Q4_K_M.gguf",
        "local_filename": "flux-2-klein-4b-Q4_K_M.gguf",
    },
    {
        "repo_filename": "my_cloth_swap_lora.safetensors",
        "local_filename": "my_cloth_swap_lora.safetensors",
    },
    {
        "repo_filename": "full_encoder_small_decoder.safetensors",
        "local_filename": "full_encoder_small_decoder.safetensors",
    },
]


def _repo_file_index(repo_id: str) -> Dict[str, str]:
    """List every file actually in the repo, keyed by lowercased basename
    (so a subfolder path or different case still resolves against
    EXPECTED_FILES' bare filenames)."""
    from huggingface_hub import list_repo_files

    files = list_repo_files(repo_id)
    return {Path(f).name.lower(): f for f in files}


def download_all(
    repo_id: str = REPO_ID, weights_dir: Path = WEIGHTS_DIR, force: bool = False
) -> int:
    """Returns the number of files that failed to resolve/download (0 = fully OK)."""
    from huggingface_hub import hf_hub_download

    weights_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Checking '%s' against %s ...", repo_id, weights_dir)

    try:
        index = _repo_file_index(repo_id)
    except Exception as exc:
        logger.error("Could not list files in %s: %s", repo_id, exc)
        logger.error(
            "If this repo is gated/private, set HF_TOKEN in backend/.env. "
            "If the repo id itself is wrong, fix REPO_ID in this script."
        )
        return len(EXPECTED_FILES)

    failures = 0
    for entry in EXPECTED_FILES:
        target = weights_dir / entry["local_filename"]
        if target.exists() and not force:
            logger.info(
                "Have %s already — skipping (--force to redownload).",
                entry["local_filename"],
            )
            continue

        repo_path = index.get(entry["repo_filename"].lower())
        if repo_path is None:
            logger.error(
                "Expected '%s' not found in %s. Files actually in that repo: %s",
                entry["repo_filename"],
                repo_id,
                sorted(index.values()),
            )
            logger.error(
                "Update EXPECTED_FILES in this script to match the real filenames, then rerun."
            )
            failures += 1
            continue

        logger.info(
            "Downloading %s (this only happens once — cached after) ...", repo_path
        )
        downloaded_path = Path(
            hf_hub_download(
                repo_id=repo_id, filename=repo_path, local_dir=str(weights_dir)
            )
        )
        if downloaded_path != target:
            # hf_hub_download preserves any subfolder structure from the repo;
            # flatten it since ComfyUI's mount expects one flat directory.
            target.parent.mkdir(parents=True, exist_ok=True)
            downloaded_path.replace(target)
        logger.info("Saved %s", target)

    logger.info("Current contents of %s:", weights_dir)
    for f in sorted(weights_dir.iterdir()):
        if f.is_file():
            logger.info("  %-40s %8.1f MB", f.name, f.stat().st_size / 1e6)

    return failures


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    exit_code = download_all(force=force_flag)
    sys.exit(1 if exit_code else 0)
