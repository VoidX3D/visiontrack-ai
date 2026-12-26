"""Logging setup: rotating diagnostic log file + optional console output."""

from __future__ import annotations

import logging
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path

from .config import OUTPUT_DIR

LOG_FORMAT = "%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s"


def setup_logging(
    log_dir: Path | None = None, *, console: bool = True, level: int = logging.INFO
) -> logging.Logger:
    """Configure the 'visiontrack' logger once (safe to call repeatedly)."""
    directory = log_dir or (OUTPUT_DIR / "logs")
    directory.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("visiontrack")
    logger.setLevel(level)
    logger.propagate = False

    # Remove handlers we created previously (useful for tests with temp dirs).
    for handler in list(logger.handlers):
        if getattr(handler, "_visiontrack", False):
            logger.removeHandler(handler)
            handler.close()

    fmt = logging.Formatter(LOG_FORMAT)
    try:
        file_handler = RotatingFileHandler(
            directory / "app.log", maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
        file_handler.setFormatter(fmt)
        file_handler._visiontrack = True  # type: ignore[attr-defined]
        logger.addHandler(file_handler)
    except OSError as exc:  # disk full / read-only — keep running without file log
        print(f"[VisionTrack] Could not open log file: {exc}", file=sys.stderr)

    if console:
        stream = logging.StreamHandler(sys.stderr)
        stream.setFormatter(fmt)
        stream.setLevel(logging.WARNING)
        stream._visiontrack = True  # type: ignore[attr-defined]
        logger.addHandler(stream)

    return logger
