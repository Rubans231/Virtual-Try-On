"""
Shared pytest fixtures for the generation-backend test suite.

`fake_settings` stands in for `app.core.config.settings` so these tests stay
hermetic and fast: no real Postgres/Redis/RabbitMQ connection, no reading a
.env file, no torch/diffusers import. It's installed into `sys.modules` as
`app.core.config` before the module under test imports it, then removed
after the test so later tests (or the app importing for real) get the real
thing back.
"""
from __future__ import annotations

import sys
import types
from dataclasses import dataclass, field
from typing import List

import pytest


@dataclass
class _FakeSettings:
    DEFAULT_GENERATION_BACKEND: str = "inpainting"
    GENERATION_BACKENDS_ENABLED: List[str] = field(
        default_factory=lambda: ["inpainting", "flux_transformer"]
    )
    LOG_LEVEL: str = "INFO"
    LOG_FORMAT: str = "text"


@pytest.fixture
def fake_settings(monkeypatch):
    """Install a fake `app.core.config` module with a fresh `settings` object,
    and drop any already-imported generation/worker modules so they re-import
    against this fake instead of a previous test's state."""
    settings = _FakeSettings()
    fake_module = types.ModuleType("app.core.config")
    fake_module.settings = settings
    monkeypatch.setitem(sys.modules, "app.core.config", fake_module)

    for mod_name in list(sys.modules):
        if mod_name.startswith("app.core.generation"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    yield settings

    # Also reset the registry's cached singletons so the next test (which
    # may install a different fake_settings) doesn't see stale instances.
    if "app.core.generation.registry" in sys.modules:
        sys.modules["app.core.generation.registry"].reset_registry_cache()
