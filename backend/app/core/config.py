from pydantic import model_validator
from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    PROJECT_NAME: str = "VTON API"
    API_V1_STR: str = "/api/v1"

    # Postgres
    POSTGRES_SERVER: str = "localhost"
    POSTGRES_USER: str = "postgres"
    POSTGRES_PASSWORD: str = "password"
    POSTGRES_DB: str = "vton"
    SQLALCHEMY_DATABASE_URI: str | None = None

    # Redis / Celery
    REDIS_HOST: str = "127.0.0.1"
    REDIS_PORT: int = 6379

    # RabbitMQ
    RABBITMQ_HOST: str = "127.0.0.1"
    RABBITMQ_PORT: int = 5672
    RABBITMQ_USER: str = "guest"
    RABBITMQ_PASS: str = "guest"

    CELERY_BROKER_URL: str | None = None
    CELERY_RESULT_BACKEND: str | None = None

    # Keys based on environment
    GEMINI_API_KEY: str | None = None
    # Google deprecates/retires Gemini model names frequently (gemini-2.5-flash-lite
    # was returning 404s for new users as of July 2026) — kept configurable
    # rather than hardcoded in tasks.py so a model retirement is a one-line
    # .env change, not a code change. Check https://ai.google.dev/gemini-api/docs/changelog
    # if this one stops working too.
    GEMINI_METADATA_MODEL: str = "gemini-3.1-flash-lite"
    HF_TOKEN: str | None = None  # For downloading private HuggingFace weights

    # Resource Management
    UNLOAD_PIPELINE_AFTER_TASK: bool = True

    # --- Inpainting Mode (SD 1.5 + DensePose + IP-Adapter) ---
    # VTON Pipeline Tuning (for color accuracy)
    VTON_IP_ADAPTER_SCALE: float = (
        1.0  # Lower = less garment style influence (default was 1.0)
    )
    VTON_CONTROLNET_SCALE: float = 1.0  # Lower = less pose rigidity (default was 1.0)
    VTON_INFERENCE_STRENGTH: float = (
        0.99  # Lower = preserve more of original (default was 0.99)
    )
    VTON_GUIDANCE_SCALE: float = 7.5  # CFG scale for prompt adherence
    VTON_VAE_FULL_PRECISION: bool = False  # Decode VAE in float32 for better colors

    # --- Transformer Mode (Flux 2 via ComfyUI) ---
    WEIGHTS_DIR: str = (
        "./app/core/weights"  # Container path where model files are stored
    )
    # docker-compose.yml already sets this env var on api/worker-transformer;
    # comfyui_pipeline.py previously had it hardcoded to the same value —
    # wired up here so the env var actually does something.
    COMFYUI_URL: str = "http://comfyui:8188"

    # --- Mage-Flow-Edit-Turbo ---
    # "none" | "8bit" | "4bit" — see app/core/generation/backends/mage_flow_backend.py
    # for the honest caveats: not verified against mage_flow's actual
    # from_pretrained() signature, and quantizing this specific model's
    # encoder may affect fidelity to the reference images more than a
    # typical text-only encoder would (it encodes the images too).
    MAGE_FLOW_TEXT_ENCODER_QUANTIZATION: str = "none"
    # Lower this first (768, 512) if you're VRAM-constrained — it's the
    # guaranteed-safe lever, unlike the quantization option above.
    MAGE_FLOW_MAX_SIZE: int = 1024

    # These are auto-computed in model_validator below
    LOCAL_FLUX_GGUF_PATH: str | None = None
    LOCAL_FLUX_CONFIG_PATH: str | None = None
    LOCAL_TAEF1_PATH: str | None = None
    LOCAL_VTON_LORA_PATH: str | None = None

    # Generation parameters for transformer mode
    VTON_TRANSFORMER_STEPS: int = 4
    VTON_TRANSFORMER_GUIDANCE: float = 1.0
    VTON_LORA_SCALE: float = 0.8

    # --- Image Generation Backend Registry ---
    # Which backend the API falls back to when a caller doesn't specify one.
    # This does NOT change the existing /tryon `mode` request field — that
    # still works exactly as before. It matters for the generic
    # `run_generation_task` and for `registry.default_backend()`.
    DEFAULT_GENERATION_BACKEND: str = "inpainting"

    # Which registered backends are actually usable. Empty list = all
    # registered backends are enabled. Restrict this in production to avoid
    # accidentally routing traffic to an unbenchmarked/incomplete backend
    # (e.g. the "krea" template).
    GENERATION_BACKENDS_ENABLED: list[str] = ["inpainting", "flux_transformer"]

    # --- Structured Logging ---
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = (
        "text"  # "text" (human-readable) | "json" (one JSON object per line)
    )

    # --- Language Model Backend Registry (AI Stylist) ---
    # Local Gemma 4 E4B (released April 2026, Apache 2.0) via llama-server by
    # default; Gemini API as the VRAM-constrained fallback (see docs/llm_backends.md).
    DEFAULT_LLM_BACKEND: str = "gemma_local"
    LLM_FALLBACK_BACKEND: str = "gemini"
    LLM_BACKENDS_ENABLED: list[str] = ["gemma_local", "gemini"]

    LOCAL_LLM_BASE_URL: str = "http://llama-server:8080"
    LOCAL_LLM_MODEL_NAME: str = "gemma-4-e4b"
    LOCAL_LLM_TIMEOUT_SECONDS: float = 60.0

    GEMINI_CHAT_MODEL: str = "gemini-3.1-flash-lite"

    # --- CORS ---
    # Both frontends' dev-server origins, allowed by default. Add your
    # deployed frontend's real origin here (or override via .env) once
    # this isn't just running on localhost anymore.
    CORS_ALLOWED_ORIGINS: list[str] = [
        "http://localhost:3000",  # React/Next.js (frontend/)
        "http://localhost:5173",  # SvelteKit (frontend-svelte/)
    ]

    class Config:
        env_file = ".env"

    @model_validator(mode="after")
    def compute_settings(self):
        if not self.SQLALCHEMY_DATABASE_URI:
            self.SQLALCHEMY_DATABASE_URI = f"postgresql://{self.POSTGRES_USER}:{self.POSTGRES_PASSWORD}@{self.POSTGRES_SERVER}/{self.POSTGRES_DB}"
        if not self.CELERY_BROKER_URL:
            self.CELERY_BROKER_URL = f"amqp://{self.RABBITMQ_USER}:{self.RABBITMQ_PASS}@{self.RABBITMQ_HOST}:{self.RABBITMQ_PORT}//"
        if not self.CELERY_RESULT_BACKEND:
            self.CELERY_RESULT_BACKEND = (
                f"redis://{self.REDIS_HOST}:{self.REDIS_PORT}/0"
            )

        # Transformer mode — offline weight paths
        if not self.LOCAL_FLUX_GGUF_PATH:
            self.LOCAL_FLUX_GGUF_PATH = f"{self.WEIGHTS_DIR}/flux-2-klein-4b-Q2_K.gguf"
        if not self.LOCAL_FLUX_CONFIG_PATH:
            self.LOCAL_FLUX_CONFIG_PATH = f"{self.WEIGHTS_DIR}/flux-config"
        if not self.LOCAL_TAEF1_PATH:
            self.LOCAL_TAEF1_PATH = f"{self.WEIGHTS_DIR}/taef1"
        if not self.LOCAL_VTON_LORA_PATH:
            self.LOCAL_VTON_LORA_PATH = (
                f"{self.WEIGHTS_DIR}/vton_cloth_swap.safetensors"
            )

        return self


settings = Settings()
