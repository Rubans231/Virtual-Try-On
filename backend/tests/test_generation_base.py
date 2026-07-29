"""
Tests for `ImageGenerationBackend.run()` — the template method every backend
(inpainting, flux_transformer, sdxl, krea, and anything added later) gets
for free: input validation, timing, structured logging, and error
normalization.

These use small fake backends rather than the real inpainting/flux
implementations on purpose — the point of this file is to test the shared
`run()` behavior in isolation, not any one backend's inference logic. No
GPU, model weights, or network required.
"""

from __future__ import annotations

import time

import pytest

from app.core.generation.base import GenerationResult, ImageGenerationBackend
from app.core.generation.exceptions import (
    InferenceError,
    InvalidInputError,
    ModelLoadError,
)


class _FakeSuccessBackend(ImageGenerationBackend):
    name = "fake_success"

    def _generate(self, person_image_path, garment_image_path, **kwargs):
        time.sleep(0.01)
        return "/tmp/result.png", {"engine": "fake"}


class _FakeRawFailureBackend(ImageGenerationBackend):
    """Simulates a backend that lets an unexpected exception escape —
    e.g. a library raising something we didn't anticipate."""

    name = "fake_raw_failure"

    def _generate(self, person_image_path, garment_image_path, **kwargs):
        raise ValueError("boom")


class _FakeTypedFailureBackend(ImageGenerationBackend):
    """Simulates a backend that raises one of our own typed errors."""

    name = "fake_typed_failure"

    def _generate(self, person_image_path, garment_image_path, **kwargs):
        raise ModelLoadError("weights missing", backend=self.name)


def test_run_returns_generation_result_on_success():
    backend = _FakeSuccessBackend()

    result = backend.run("person.jpg", "garment.jpg")

    assert isinstance(result, GenerationResult)
    assert result.output_path == "/tmp/result.png"
    assert result.backend == "fake_success"
    assert result.metadata == {"engine": "fake"}
    assert result.duration_seconds >= 0.01


def test_run_wraps_unexpected_exceptions_in_inference_error():
    backend = _FakeRawFailureBackend()

    with pytest.raises(InferenceError) as exc_info:
        backend.run("person.jpg", "garment.jpg")

    assert "boom" in str(exc_info.value)
    assert exc_info.value.backend == "fake_raw_failure"
    assert (
        exc_info.value.cause is not None
    )  # original ValueError preserved via __cause__/`.cause`


def test_run_lets_typed_generation_errors_propagate_unchanged():
    backend = _FakeTypedFailureBackend()

    with pytest.raises(ModelLoadError):
        backend.run("person.jpg", "garment.jpg")


@pytest.mark.parametrize(
    "person_path,garment_path",
    [
        ("", "garment.jpg"),
        ("person.jpg", ""),
        (None, "garment.jpg"),
    ],
)
def test_run_rejects_missing_input_before_calling_generate(person_path, garment_path):
    backend = _FakeSuccessBackend()

    with pytest.raises(InvalidInputError):
        backend.run(person_path, garment_path)


def test_default_no_op_lifecycle_hooks_dont_raise():
    # warmup()/shutdown() are optional; the base class provides no-ops so a
    # minimal backend that only implements _generate() still works everywhere
    # code calls warmup()/shutdown() defensively.
    backend = _FakeSuccessBackend()
    backend.warmup()
    backend.shutdown()
