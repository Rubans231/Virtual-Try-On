"""
Tests for `app.worker.generation_tasks.run_generation_task`.

NOTE ON VERIFICATION: this file needs celery + SQLAlchemy importable
(both already in requirements.txt), which weren't available in the sandbox
this refactor was authored in — so unlike test_generation_base.py and
test_generation_registry.py, these were NOT executed before being handed to
you. Run `pytest tests/test_generation_tasks.py` after
`pip install -r requirements.txt -r requirements-dev.txt` to confirm.

The DB session and the resolved backend are both mocked, so this doesn't
need a running Postgres, Redis, or RabbitMQ — it only exercises the task's
own control flow (fetch garment -> run backend -> move output -> shape the
returned dict).
"""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from app.core.generation.base import GenerationResult
from app.core.generation.exceptions import InferenceError

VALID_GARMENT_ID = "00000000-0000-0000-0000-000000000000"


@pytest.fixture
def fake_garment():
    garment = MagicMock()
    garment.processed_image_path = "media/processed/garment.png"
    return garment


def _session_returning(garment):
    session = MagicMock()
    session.query.return_value.filter.return_value.first.return_value = garment
    return session


def test_completes_and_moves_output_to_requested_path(tmp_path, fake_garment):
    from app.worker import generation_tasks

    src = tmp_path / "src.png"
    src.write_bytes(b"fake-image-bytes")
    dest = tmp_path / "dest.png"

    fake_result = GenerationResult(
        output_path=str(src), backend="inpainting", duration_seconds=1.23, metadata={}
    )

    with (
        patch(
            "app.worker.generation_tasks.SessionLocal",
            return_value=_session_returning(fake_garment),
        ),
        patch("app.worker.generation_tasks.get_backend") as mock_get_backend,
    ):
        mock_get_backend.return_value.run.return_value = fake_result

        result = generation_tasks.run_generation_task(
            "inpainting", "media/raw/person.jpg", VALID_GARMENT_ID, str(dest)
        )

    assert result == {
        "status": "completed",
        "result_path": str(dest),
        "backend": "inpainting",
        "duration_seconds": 1.23,
    }
    assert dest.exists()
    assert not src.exists()  # moved, not copied


def test_returns_failed_dict_when_garment_missing():
    from app.worker import generation_tasks

    with patch(
        "app.worker.generation_tasks.SessionLocal",
        return_value=_session_returning(None),
    ):
        result = generation_tasks.run_generation_task(
            "inpainting", "media/raw/person.jpg", VALID_GARMENT_ID, "out.png"
        )

    assert result["status"] == "failed"
    assert "not found" in result["error"].lower()


def test_returns_failed_dict_when_garment_not_processed_yet(fake_garment):
    from app.worker import generation_tasks

    fake_garment.processed_image_path = None
    with patch(
        "app.worker.generation_tasks.SessionLocal",
        return_value=_session_returning(fake_garment),
    ):
        result = generation_tasks.run_generation_task(
            "inpainting", "media/raw/person.jpg", VALID_GARMENT_ID, "out.png"
        )

    assert result["status"] == "failed"


def test_catches_generation_error_from_backend(fake_garment):
    from app.worker import generation_tasks

    with (
        patch(
            "app.worker.generation_tasks.SessionLocal",
            return_value=_session_returning(fake_garment),
        ),
        patch("app.worker.generation_tasks.get_backend") as mock_get_backend,
    ):
        mock_get_backend.return_value.run.side_effect = InferenceError(
            "model exploded", backend="inpainting"
        )

        result = generation_tasks.run_generation_task(
            "inpainting", "media/raw/person.jpg", VALID_GARMENT_ID, "out.png"
        )

    assert result["status"] == "failed"
    assert "model exploded" in result["error"]
    assert result["backend"] == "inpainting"


def test_never_lets_an_unexpected_exception_crash_the_worker(fake_garment):
    """The task's outer except Exception is the final safety net — even a
    totally unanticipated error (e.g. a bug in our own code) should come back
    as a failed-status dict, not an unhandled exception that kills the
    Celery worker process."""
    from app.worker import generation_tasks

    with (
        patch(
            "app.worker.generation_tasks.SessionLocal",
            return_value=_session_returning(fake_garment),
        ),
        patch(
            "app.worker.generation_tasks.get_backend",
            side_effect=RuntimeError("totally unexpected"),
        ),
    ):
        result = generation_tasks.run_generation_task(
            "inpainting", "media/raw/person.jpg", VALID_GARMENT_ID, "out.png"
        )

    assert result["status"] == "failed"
    assert "totally unexpected" in result["error"]
