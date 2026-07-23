"""
Tests for `app.core.generation.registry` — the config-driven factory that
resolves a backend name to a singleton `ImageGenerationBackend` instance.

Uses the `fake_settings` fixture (see conftest.py) so these run without a
real Postgres/Redis/RabbitMQ connection or a `.env` file — just the
lightweight backend classes themselves, whose heavy dependencies (torch,
diffusers, rembg) are only imported inside methods, never at module load.
"""
from __future__ import annotations

import pytest

from app.core.generation.exceptions import BackendNotRegisteredError


def test_get_backend_returns_cached_singleton(fake_settings):
    from app.core.generation import registry

    first = registry.get_backend("inpainting")
    second = registry.get_backend("inpainting")

    assert first is second
    assert first.name == "inpainting"


def test_get_backend_raises_for_unknown_name(fake_settings):
    from app.core.generation import registry

    with pytest.raises(BackendNotRegisteredError):
        registry.get_backend("does_not_exist")


def test_get_backend_respects_enabled_list(fake_settings):
    from app.core.generation import registry

    fake_settings.GENERATION_BACKENDS_ENABLED = ["flux_transformer"]  # inpainting excluded

    with pytest.raises(BackendNotRegisteredError):
        registry.get_backend("inpainting")

    backend = registry.get_backend("flux_transformer")
    assert backend.name == "flux_transformer"


def test_empty_enabled_list_means_everything_enabled(fake_settings):
    from app.core.generation import registry

    fake_settings.GENERATION_BACKENDS_ENABLED = []

    # Should not raise for any registered backend, including the SDXL
    # example and the Krea template (import succeeds even though calling
    # KreaBackend.run() would raise ModelLoadError — that's a separate concern).
    for name in ("inpainting", "flux_transformer", "sdxl", "krea"):
        assert registry.get_backend(name).name == name


def test_register_backend_supports_runtime_plugins(fake_settings):
    from app.core.generation import registry
    from app.core.generation.base import ImageGenerationBackend

    class _PluginBackend(ImageGenerationBackend):
        name = "plugin"

        def _generate(self, person_image_path, garment_image_path, **kwargs):
            return "/tmp/out.png", {}

    registry.register_backend("plugin", f"{__name__}:_PluginBackend")
    fake_settings.GENERATION_BACKENDS_ENABLED = []

    backend = registry.get_backend("plugin")
    assert isinstance(backend, _PluginBackend)


def test_default_backend_uses_configured_name(fake_settings):
    from app.core.generation import registry

    fake_settings.DEFAULT_GENERATION_BACKEND = "flux_transformer"

    assert registry.default_backend().name == "flux_transformer"


def test_available_backends_reflects_enabled_list(fake_settings):
    from app.core.generation import registry

    fake_settings.GENERATION_BACKENDS_ENABLED = ["inpainting"]

    assert registry.available_backends() == ["inpainting"]
