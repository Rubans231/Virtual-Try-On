"""
Launch Script for ComfyUI VTON Pipeline:
1. Installs ComfyUI environment and custom nodes if not already initialized.
2. Maps ComfyUI model paths to /app/app/core/weights.
3. Downloads missing weights via huggingface-cli directly into host-bound storage.
4. Launches the ComfyUI server with custom media directories.
"""

import logging
import subprocess
import sys
from pathlib import Path

# Configure Logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def run_command_live(command: str):
    """Executes a shell command and streams live stdout/stderr output line by line."""
    logger.info(f"Executing: {command}")

    process = subprocess.Popen(
        command,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,  # Line-buffered for instant terminal rendering
    )

    # Stream line-by-line so Docker Compose captures complete log lines cleanly
    for line in iter(process.stdout.readline, ""):
        sys.stdout.write(line)
        sys.stdout.flush()

    process.stdout.close()
    return_code = process.wait()

    if return_code != 0:
        logger.error(f"Command failed with exit code {return_code}: {command}")
        raise subprocess.CalledProcessError(return_code, command)


def main():
    comfy_root = Path.home() / "comfy" / "ComfyUI"

    # -------------------------------------------------------------------
    # 1. Environment Setup (Guarded to run only on first setup)
    # -------------------------------------------------------------------
    if not comfy_root.exists():
        logger.info("ComfyUI directory not found. Initializing setup...")
        setup_commands = [
            "comfy --skip-prompt --no-enable-telemetry --workspace=/app/ComfyUI install --nvidia --fast-deps",
            "comfy --workspace=/app/ComfyUI node install ComfyUI-GGUF --uv-compile --verbose",
        ]
        for cmd in setup_commands:
            run_command_live(cmd)
    else:
        logger.info("ComfyUI environment already initialized. Skipping installation.")

    # -------------------------------------------------------------------
    # 1. Custom Node Installation Guard (Check for ComfyUI-GGUF specifically)
    # -------------------------------------------------------------------
    gguf_node_dir = comfy_root / "custom_nodes" / "ComfyUI-GGUF"

    if not gguf_node_dir.exists():
        logger.info("ComfyUI-GGUF node not found. Installing City96/ComfyUI-GGUF...")
        run_command_live(
            f"git clone https://github.com/city96/ComfyUI-GGUF {gguf_node_dir}"
        )
        req_file = gguf_node_dir / "requirements.txt"
        if req_file.exists():
            run_command_live(f"pip install -r {req_file}")
    else:
        logger.info("ComfyUI-GGUF custom node already present. Skipping clone.")

    # -------------------------------------------------------------------
    # 2. Map ComfyUI Models to Backend Weights Directory
    # -------------------------------------------------------------------
    extra_paths_file = comfy_root / "extra_model_paths.yaml"

    yaml_config = """
backend_weights:
    base_path: /app/app/core/weights
    checkpoints: ./
    clip: ./
    vae: ./
    unet: ./
    loras: ./
"""

    if comfy_root.exists():
        with open(extra_paths_file, "w") as f:
            f.write(yaml_config.strip())
        logger.info(f"Updated model paths configuration at {extra_paths_file}")
    else:
        logger.warning(
            f"Directory {comfy_root} not found. Failed to write {extra_paths_file}."
        )

    # -------------------------------------------------------------------
    # 3. Download Missing Model Weights via huggingface-cli
    # -------------------------------------------------------------------
    weights_dir = Path("/app/app/core/weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    repo_id = "Rupz25/vton-cloth-swap-lora"
    expected_models = [
        "Qwen3-VL-4B-Instruct-Q4_K_M.gguf",
        "flux-2-klein-4b-Q4_K_M.gguf",
        "my_cloth_swap_lora.safetensors",
        "full_encoder_small_decoder.safetensors",
    ]

    logger.info("Checking for required model weights...")
    for model in expected_models:
        target_path = weights_dir / model
        if not target_path.exists():
            logger.info(
                f"Missing model [{model}]. Downloading from Hugging Face ({repo_id})..."
            )
            download_cmd = (
                f"huggingface-cli download {repo_id} {model} --local-dir {weights_dir}"
            )
            run_command_live(download_cmd)
            logger.info(f"Successfully downloaded [{model}].")
        else:
            logger.info(f"Model [{model}] already exists on disk. Skipping download.")

    # -------------------------------------------------------------------
    # 4. Launch ComfyUI Server (With live output flags)
    # -------------------------------------------------------------------
    logger.info("Setup complete. Launching ComfyUI Server...")

    # Path where comfy-cli installed ComfyUI
    comfy_workspace = Path.home() / "comfy" / "ComfyUI"

    # Explicitly pass --workspace so comfy-cli finds main.py directly
    run_command_live(
        f"comfy --skip-prompt --workspace {comfy_workspace} launch -- "
        f"--listen 0.0.0.0 --port 8188 "
        f"--input-directory /app/media --output-directory /app/media/results"
    )


if __name__ == "__main__":
    main()
