"""
Structured logging setup, shared by the FastAPI process (`main.py`) and
Celery worker processes (`celery_app.py`, via the `after_setup_logger` /
`after_setup_task_logger` signals) so both emit consistent, parseable logs.

Controlled by two settings (see config.py):
    LOG_LEVEL  - "INFO" (default), "DEBUG", "WARNING", ...
    LOG_FORMAT - "text" (default, human-readable) | "json" (one JSON object
                 per line — pipe this into any log aggregator)
"""

from __future__ import annotations

import json
import logging
import sys
from typing import Any

from app.core.config import settings

# Standard attributes every LogRecord has — anything beyond these came from
# `extra={...}` and should be surfaced in the structured payload.
_RESERVED = set(logging.LogRecord("", 0, "", 0, "", (), None).__dict__.keys()) | {
    "message",
    "asctime",
}


class JSONFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, "%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in _RESERVED and key not in payload:
                payload[key] = value
        if record.exc_info:
            payload["exc_info"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def setup_logging(force: bool = False) -> None:
    """
    Configure root logging once, at settings.LOG_LEVEL, in either JSON or
    plain-text form (settings.LOG_FORMAT). Safe to call multiple times —
    a second call is a no-op unless `force=True`, so both the API process
    and a Celery worker can call this without fighting over handlers.
    """
    root = logging.getLogger()
    if root.handlers and not force:
        return

    root.handlers.clear()
    handler = logging.StreamHandler(sys.stdout)

    if settings.LOG_FORMAT.lower() == "json":
        handler.setFormatter(JSONFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-8s | %(name)s | %(message)s")
        )

    root.addHandler(handler)
    root.setLevel(settings.LOG_LEVEL.upper())
