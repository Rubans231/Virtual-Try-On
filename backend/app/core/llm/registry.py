"""
Config-driven registry/factory for language-model backends. Mirrors
`app.core.generation.registry` exactly — same lazy-import-on-first-use
pattern, same enabled-list/default-backend config knobs.

To add a new backend: implement `LanguageModelBackend`, add an entry to
`_BACKEND_PATHS`, add its name to `LLM_BACKENDS_ENABLED` if you want it on.
"""
from __future__ import annotations

import importlib
import logging
import threading
from typing import Dict, List, Type

from app.core.config import settings
from app.core.llm.base import LanguageModelBackend
from app.core.llm.exceptions import BackendNotRegisteredError

logger = logging.getLogger("vton.llm")

_BACKEND_PATHS: Dict[str, str] = {
    "gemma_local": "app.core.llm.backends.gemma_local_backend:GemmaLocalBackend",
    "gemini": "app.core.llm.backends.gemini_backend:GeminiBackend",
}

_instances: Dict[str, LanguageModelBackend] = {}
_lock = threading.Lock()


def register_backend(name: str, import_path: str) -> None:
    _BACKEND_PATHS[name] = import_path


def _import_backend_class(import_path: str) -> Type[LanguageModelBackend]:
    module_path, class_name = import_path.split(":")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def get_backend(name: str) -> LanguageModelBackend:
    if name not in _BACKEND_PATHS:
        raise BackendNotRegisteredError(
            f"No LLM backend registered under '{name}'. Known: {sorted(_BACKEND_PATHS)}"
        )

    enabled = settings.LLM_BACKENDS_ENABLED
    if enabled and name not in enabled:
        raise BackendNotRegisteredError(
            f"LLM backend '{name}' is registered but not enabled (LLM_BACKENDS_ENABLED={enabled})"
        )

    with _lock:
        if name not in _instances:
            logger.info("llm.backend_loading", extra={"backend": name})
            backend_cls = _import_backend_class(_BACKEND_PATHS[name])
            _instances[name] = backend_cls()
    return _instances[name]


def default_backend() -> LanguageModelBackend:
    return get_backend(settings.DEFAULT_LLM_BACKEND)


def get_backend_with_fallback() -> LanguageModelBackend:
    """
    Return the default backend, falling back to `settings.LLM_FALLBACK_BACKEND`
    if the default fails its health check. This is the VRAM-constrained
    escape hatch: default to local Gemma, fall back to Gemini if the local
    server isn't up (e.g. dev machine with no GPU headroom that day).
    """
    primary = default_backend()
    if primary.health_check():
        return primary

    fallback_name = settings.LLM_FALLBACK_BACKEND
    if not fallback_name or fallback_name == settings.DEFAULT_LLM_BACKEND:
        return primary  # no distinct fallback configured; let it fail loudly

    logger.warning(
        "llm.falling_back",
        extra={"primary": primary.name, "fallback": fallback_name},
    )
    return get_backend(fallback_name)


def available_backends() -> List[str]:
    enabled = settings.LLM_BACKENDS_ENABLED
    names = enabled if enabled else list(_BACKEND_PATHS)
    return sorted(n for n in names if n in _BACKEND_PATHS)


def reset_registry_cache() -> None:
    with _lock:
        _instances.clear()
