# VTON (Virtual Try-On) Application

An intelligent, microservice-based Virtual Try-On application. It combines semantic search with generative AI to provide a seamless product discovery and try-on experience.

## Features

- **Virtual Try-On**: Generate realistic try-on images using a dual generative pipeline — a Stable Diffusion route and a toggleable Flux-2 route.
- **Semantic Search**: Text-to-image and image-to-image search capabilities powered by `sentence-transformers` and `pgvector`.
- **Microservice Architecture**:
  - **Backend**: FastAPI (Async)
  - **Frontend**: Next.js
  - **Workers**: Celery + RabbitMQ (Scalable & GPU-accelerated)
  - **Database**: PostgreSQL (pgvector)

## Generative Pipelines

The system supports two interchangeable generation routes, selectable at inference time:

### 1. Stable Diffusion route
The original try-on pipeline, built on Stable Diffusion for garment-swap inpainting.

### 2. Flux-2 route (toggleable)
An alternative pipeline built around a **Quantized Rectified Flow Transformer (Flux-2 Klein)** with a custom **LoRA adapter** fine-tuned for cloth-swap tasks. Highlights, based on our internal research writeup (see [Research](#research) below):

- Runs at **Q2 quantization**, fitting fully in VRAM on consumer 12 GB GPUs.
- Uses **fixed-step flow matching at 4 denoising steps**, bringing inference down to roughly 8–10 seconds per image on 12 GB VRAM hardware (vs. 25–60s for typical full diffusion pipelines).
- LoRA adapter (default merge strength 0.85) preserves high-frequency garment detail — logos, embroidery, knit texture — that standard diffusion pipelines tend to blur.
- Automated preprocessing: `Rembg` for garment background/foreground extraction, Gemini Flash API for garment captioning, `Qwen_4b` (quantized) as the text/image conditioning encoder.

Both routes share the same FastAPI → RabbitMQ → Celery → Redis backend, so switching routes doesn't change the deployment topology — only which model the worker loads.

## Documentation

- **[Master Plan](https://github.com/Rubans231/Virtual-Try-On/blob/main/docs/master_plan.md)**: Project roadmap and high-level goals.
- **[Architecture Overview](https://github.com/Rubans231/Virtual-Try-On/blob/main/docs/architecture_overview.md)**: System design and component interaction.
- **[Backend Architecture](https://github.com/Rubans231/Virtual-Try-On/blob/main/docs/backend_architecture.md)**: Detailed API and worker design.
- **[Frontend Architecture](https://github.com/Rubans231/Virtual-Try-On/blob/main/docs/frontend_architecture.md)**: Frontend components and state management.
- **[Generation Backends](docs/generation_backends.md)**: The `ImageGenerationBackend` interface behind both routes, and how to plug in a new one (SDXL, Krea, or anything else).

## Research

[`docs/journal.docx`](docs/PAPER.md) is our project writeup covering the Flux-2 route in depth: motivation, related work (CP-VTON+, VITON-HD, GP-VTON, TryOnDiffusion, StableVITON, OOTDiffusion, IDM-VTON, CAT-DM), the quantized rectified flow + LoRA architecture, dataset preparation, and evaluation.

Summary of what's in there:
- **Problem**: existing GAN- and diffusion-based VTON methods either distort textures/warp garments poorly, or are too slow (25–60s) for real-time use.
- **Approach**: a Flux-2 Klein backbone (rectified flow transformer) distilled and quantized to Q2, paired with a LoRA adapter trained on a ~90-sample custom dataset (garment images + human images + ComfyUI-generated targets), running fixed-step flow matching at 4 steps.
- **Result**: ~6-8s generation on 12 GB VRAM hardware in the optimized configuration.
- **Scaling test**: near-linear throughput scaling across Celery workers (~30 req/min single worker → ~60 req/min with two workers).
- **Search eval**: 0.78 top-5 precision on text-to-image garment retrieval over a 500-item catalog.
- **Future work**: broader LoRA training data (body types, skin tones, poses), single-pass full-outfit generation, ControlNet/DensePose conditioning for non-frontal poses, video VTON, and a lighter mobile-oriented model variant.

## Quick Start (Docker Compose)

Best for local testing with GPU support.

**Prerequisites**: an NVIDIA GPU with [nvidia-container-toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) installed on the host if you're using either generation profile — `worker-inpainting`, `comfyui` request a GPU via Docker Compose's `deploy.resources.reservations.devices`. `docker compose` (Compose V2) **v2.20+** is required — the `model-downloader` init step uses the `service_completed_successfully` dependency condition, which older versions don't support.

1. **Clone & Setup**:

   ```
   git clone <repository-url>
   cd vton
   ```

2. **Configure environment** (optional but recommended):

   Create `backend/.env` with at least:
   ```
   GEMINI_API_KEY=your-key-here
   ```
   Without it, uploads still work and garments still get background-removed, but automatic metadata tagging (category/color/pattern) is skipped — which also means the AI Stylist's search/matching quality drops, since it ranks garments using those tags.

   If `Rupz25/vton-cloth-swap-lora` (used by the `transformer` profile) is ever made gated/private, add `HF_TOKEN=hf_your_token` to a `.env` file at the **repo root** (next to `docker-compose.yml` — this is a separate file from `backend/.env` above, since it's read by Docker Compose itself, not by the app). Not needed for a public repo.

3. **Run Backend & Services** — pick a generation profile. Uploading, background removal, and metadata tagging now work regardless of which profile you choose (or neither) — they run on an always-on `worker-preprocessing` service, decoupled from both generation routes. `--profile` is a **global** flag and must come *before* `up`, not after:

   ```
   # Stable Diffusion route only:
   docker compose --profile inpainting up --build

   # Flux-2 route only — auto-downloads model weights on first run, see below:
   docker compose --profile transformer up --build

   # Both (needs enough VRAM for both to coexist, or run them on separate machines):
   docker compose --profile inpainting --profile transformer up --build
   ```

   Note: this is `docker compose` (space — the current Compose V2 plugin), not the older standalone `docker-compose` (hyphen) binary. If `docker compose` (space) isn't recognized on your machine, install/update via [Docker Desktop or the compose-plugin package](https://docs.docker.com/compose/install/).

   `--profile inpainting` builds `worker-inpainting` from `Dockerfile.inpainting`, which clones and builds Detectron2 from source — this first build can take a long time. `--profile transformer` runs two init steps before `comfyui` starts: `comfyui` (`app/core/scripts/launch_comfy.py`, pulls the Flux-2 UNET/CLIP/VAE/LoRA files from `Rupz25/vton-cloth-swap-lora` on Hugging Face into `backend/app/core/weights/`) and `comfyui-node-setup` (clones the [ComfyUI-GGUF](https://github.com/city96/ComfyUI-GGUF) custom node — required to load the GGUF-quantized Flux files — and installs its Python dependencies). Both are a few GB / a minute or two on first run only; already-present files are skipped on subsequent runs, so restarting the stack doesn't redo either step.

   **Model/package caching**: `huggingface_hub`'s cache (used by the SD1.5 pipeline and the search embedding model) and rembg's background-removal weights are now stored in named Docker volumes (`huggingface_cache`, `u2net_cache`) instead of each container's ephemeral writable layer — they survive `docker compose down` and container recreation, so restarting the stack shouldn't redownload multi-GB files anymore. If you want to reclaim that disk space entirely, `docker compose down -v` removes the volumes too (next run starts fresh).

4. **Run Frontend**:
   Open a new terminal:

   ```
   cd frontend
   npm install
   npm run dev
   ```

5. **Use**:
   - Frontend: `http://localhost:3000`
   - API Docs: `http://localhost:8000/docs`
   - Toggle the generation route (Stable Diffusion / Flux-2) from the try-on studio in the frontend, or via the relevant backend config — see [Backend Architecture](https://github.com/Rubans231/Virtual-Try-On/blob/main/docs/backend_architecture.md) for the flag/setting name.

**Troubleshooting — uploads stay as raw, unprocessed images**: `worker-preprocessing` should be running regardless of which profile(s) you started — check with `docker compose ps`. If it's not listed at all, you're on an old checkout before background removal was decoupled from the `inpainting` profile; pull latest. If it's listed but keeps restarting, check `docker compose logs -f worker-preprocessing` — the usual cause is rembg's model downloading its weights from GitHub on first use, which needs outbound network access. You can also confirm a specific upload's status directly: `GET /api/v1/ingestion/status/{task_id}` (the `task_id` is returned by the upload response) will show `"status": "failed"` with an error message if the task ran but errored, versus `"status": "PENDING"` forever if nothing is consuming the queue at all.

**Troubleshooting — `comfyui` fails with a missing-node error** (e.g. `CLIPLoaderGGUF` / `UnetLoaderGGUF` not found), or **ComfyUI-Manager seems to be missing from the web UI**: both are handled by the `comfyui-node-setup` init step now (custom nodes live in the `comfyui_custom_nodes` named volume, not a bind-mounted host folder — an earlier version of this compose file bind-mounted an empty host directory over `/root/ComfyUI/custom_nodes`, which silently wiped out the image's bundled ComfyUI-Manager instead of adding to it). If either is still missing, run `docker compose run --rm comfyui-node-setup` and check its output, then restart `comfyui`.

## Quick Start (Kubernetes)

*(Coming Soon)*
