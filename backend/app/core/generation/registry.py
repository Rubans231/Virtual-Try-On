"""
Config-driven registry/factory for image-generation backends.

Backends are registered by name -> "module.path:ClassName" and imported
lazily on first use. This preserves the existing lazy-import pattern used
throughout the codebase (e.g. `worker-transformer` never imports torch,
`worker-inpainting` never imports the ComfyUI client) — a backend's heavy
dependencies are only pulled in by the process that actually runs it.

To add a new backend:
    1. Implement `ImageGenerationBackend` in `app/core/generation/backends/`.
    2. Add an entry to `_BACKEND_PATHS` below (or call `register_backend()`
       at runtime, e.g. from a plugin/extension module).
    3. Add its name to `GENERATION_BACKENDS_ENABLED` in your `.env` if you
       want it enabled (empty/unset = all registered backends are enabled).

See docs/generation_backends.md for a full walkthrough.
"""
from __future__ import annotations

import importlib
import logging
import threading
from typing import Dict, List, Type

from app.core.config import settings
from app.core.generation.base import ImageGenerationBackend
from app.core.generation.exceptions import BackendNotRegisteredError

logger = logging.getLogger("vton.generation")

# name -> "module.path:ClassName"
_BACKEND_PATHS: Dict[str, str] = {
    "inpainting": "app.core.generation.backends.inpainting_backend:InpaintingBackend",
    "flux_transformer": "app.core.generation.backends.flux_transformer_backend:FluxTransformerBackend",
    "sdxl": "app.core.generation.backends.sdxl_backend:SDXLBackend",
    "krea": "app.core.generation.backends.krea_backend:KreaBackend",
    "mage_flow_edit": "app.core.generation.backends.mage_flow_backend:MageFlowEditBackend",
}

_instances: Dict[str, ImageGenerationBackend] = {}
_lock = threading.Lock()


def register_backend(name: str, import_path: str) -> None:
    """Register (or override) a backend at runtime, e.g. from a plugin.
    `import_path` is `"module.path:ClassName"`."""
    _BACKEND_PATHS[name] = import_path


def _import_backend_class(import_path: str) -> Type[ImageGenerationBackend]:
    module_path, class_name = import_path.split(":")
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


def get_backend(name: str) -> ImageGenerationBackend:
    """
    Return a cached singleton instance of the named backend.

    Raises `BackendNotRegisteredError` if `name` isn't registered, or is
    registered but excluded from `settings.GENERATION_BACKENDS_ENABLED`.
    """
    if name not in _BACKEND_PATHS:
        raise BackendNotRegisteredError(
            f"No backend registered under '{name}'. Known backends: {sorted(_BACKEND_PATHS)}"
        )

    enabled = settings.GENERATION_BACKENDS_ENABLED
    if enabled and name not in enabled:
        raise BackendNotRegisteredError(
            f"Backend '{name}' is registered but not enabled "
            f"(GENERATION_BACKENDS_ENABLED={enabled})"
        )

    with _lock:
        if name not in _instances:
            logger.info("generation.backend_loading", extra={"backend": name})
            backend_cls = _import_backend_class(_BACKEND_PATHS[name])
            _instances[name] = backend_cls()
    return _instances[name]


def default_backend() -> ImageGenerationBackend:
    """Return the backend configured as `settings.DEFAULT_GENERATION_BACKEND`."""
    return get_backend(settings.DEFAULT_GENERATION_BACKEND)


def available_backends() -> List[str]:
    """Names of backends that are both registered and enabled."""
    enabled = settings.GENERATION_BACKENDS_ENABLED
    names = enabled if enabled else list(_BACKEND_PATHS)
    return sorted(n for n in names if n in _BACKEND_PATHS)


def reset_registry_cache() -> None:
    """Clear cached backend instances. Mainly useful in tests."""
    with _lock:
        _instances.clear()
