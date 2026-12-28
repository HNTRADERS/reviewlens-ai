"""Structured JSON logging."""

import json
import logging
from datetime import UTC, datetime

# Only these extras are written, so a stray field cannot leak user text.
_ALLOWED_FIELDS = (
    "request_id",
    "stage",
    "code",
    "detail",
    "model",
    "duration_ms",
    "char_count",
    "failed_stages",
    "stage_ms",
)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "time": datetime.fromtimestamp(record.created, UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "event": record.getMessage(),
        }
        entry |= {name: getattr(record, name) for name in _ALLOWED_FIELDS if hasattr(record, name)}
        return json.dumps(entry)


def configure_logging(level: int = logging.INFO) -> None:
    """Send this package's logs to stderr as JSON. Safe to call repeatedly."""
    logger = logging.getLogger("reviewlens")
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.handlers = [handler]
    logger.setLevel(level)
    logger.propagate = False
