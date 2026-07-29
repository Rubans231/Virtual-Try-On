# Language Model Backends

The AI Stylist's natural-language understanding and explanation generation
go through one interface, `LanguageModelBackend`
(`backend/app/core/llm/base.py`) — deliberately the same pattern as
`ImageGenerationBackend` from the generation-backend refactor (see
`docs/generation_backends.md`). Callers never import a concrete backend
class directly; they go through `app.core.llm.registry`.

```
app/core/llm/
  base.py          LanguageModelBackend interface + LLMResponse
  exceptions.py    LLMError hierarchy
  registry.py       name -> backend, config-driven, lazy-imported
  backends/
    gemma_local_backend.py   local Gemma 4 E4B via llama-server
    gemini_backend.py         Gemini API (VRAM-constrained fallback)
```

## Why llama-server, not vLLM

This app is single-user. vLLM's PagedAttention allocator pre-reserves a
chunk of VRAM up front regardless of load, and it's a heavy dependency to
pin correctly against a specific CUDA/torch build. llama-server (llama.cpp)
has a far smaller footprint, and the rest of this repo is already
GGUF-native (Flux-2 Klein Q2, the Qwen3-4B CLIP node) — it's the more
consistent choice, not just the lighter one.

## Why Gemma 4 E4B specifically

Released April 2026, Apache 2.0, "effective 4B" sizing (~4-6GB VRAM
quantized), multimodal (text + image), and — unlike older small local
models — has native `system`-role support, so no folding the system prompt
into the first user turn. Verify the exact GGUF filename against
[unsloth/gemma-4-E4B-it-GGUF](https://huggingface.co/unsloth/gemma-4-E4B-it-GGUF)
or your uploader of choice before deploying — quant naming varies by repo,
and I couldn't confirm the exact filename `docker-compose.yml` references
from this environment.

## The VRAM-constrained fallback

`app.core.llm.registry.get_backend_with_fallback()` — used everywhere the
stylist needs an LLM call (`nlu.py`, `composer.py`) instead of
`get_backend()` directly — returns the configured default
(`DEFAULT_LLM_BACKEND=gemma_local`), but falls back to
`LLM_FALLBACK_BACKEND=gemini` if the default's `health_check()` fails.
`GemmaLocalBackend.health_check()` pings llama-server's `/health` endpoint;
`GeminiBackend.health_check()` just confirms `GEMINI_API_KEY` is set (not a
live API call — that would cost a request every health check).

Practical effect: run the `stylist-local` Compose profile if you have VRAM
to spare; otherwise just set `GEMINI_API_KEY` and skip it entirely. Nothing
else changes.

```
docker compose --profile stylist-local up --build   # local Gemma
# or, with no extra profile at all:
# set GEMINI_API_KEY in backend/.env and the stylist just uses Gemini
```

## Why chat and image generation don't fight for VRAM

The stylist is usable *before* try-on generation, by design (see
`docs/ai_stylist_architecture.md`) — so in normal usage, the LLM and the
image pipelines aren't hot on the GPU at the same time. `llama-server`
stays resident (it's cheap enough to leave running); the image pipelines
keep their existing load/unload discipline
(`app.core.generation.backends.inpainting_backend`'s `warmup()`/`shutdown()`).
If your usage pattern is different — e.g. chatting with the stylist *while*
a generation job is mid-flight on the same single GPU — budget for both
being resident simultaneously.

## Structured JSON output

`LanguageModelBackend.run(messages, expect_json=True, ...)` asks the
backend for JSON (via `response_format` where the backend supports it) and
parses the result through `LanguageModelBackend._extract_json()`, which
tolerates a raw JSON object or one wrapped in ` ```json ` fences — small
local models often add these even when told not to. If parsing still fails,
`run()` raises `LLMResponseError` rather than silently returning `None` or
guessing — `nlu.py` doesn't have a fallback for malformed JSON, so a
persistently-failing local model surfaces as an error, not a silently wrong
recommendation.

## Adding a new backend

Same shape as adding a generation backend:

1. Implement `LanguageModelBackend`, only `_complete()` is required.
2. Add it to `_BACKEND_PATHS` in `registry.py` (or `register_backend()` at
   runtime).
3. Add its name to `LLM_BACKENDS_ENABLED` in `.env`.

## Migrating garment captioning onto this layer

`extract_metadata_task` (in `app/worker/tasks.py`) still calls
`google.generativeai` directly — it predates this LLM backend layer and
wasn't touched during this refactor ("don't rewrite working functionality").
Since `GemmaLocalBackend.supports_vision = True`, moving that task onto
`LanguageModelBackend` (passing the garment image alongside a captioning
prompt) is a natural follow-up if you want metadata extraction to also run
locally — it isn't done here, just noted as the obvious next step.
