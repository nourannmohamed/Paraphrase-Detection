"""Shared progress logging for library, CLI and notebook runs."""

from __future__ import annotations

import logging
import sys
from pathlib import Path


LOGGER_NAME = "paraphrase_hmm"
DEFAULT_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
DEFAULT_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger without configuring global application logging."""
    return logging.getLogger(LOGGER_NAME if not name else f"{LOGGER_NAME}.{name}")


def configure_logging(
    log_file: str | Path | None = None,
    level: str | int = "INFO",
    console: bool = True,
    force: bool = False,
) -> logging.Logger:
    """Configure console and optional file logging for the project.

    The function is idempotent by default, so notebook cells can call it more
    than once without duplicating log lines. ``force=True`` replaces handlers,
    which is useful when a notebook changes its output file during a run.
    """
    logger = get_logger()
    resolved_level = getattr(logging, str(level).upper(), level) if isinstance(level, str) else level
    if not isinstance(resolved_level, int):
        raise ValueError(f"Unknown log level: {level}")
    logger.setLevel(resolved_level)
    logger.propagate = False

    if force:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter(DEFAULT_FORMAT, DEFAULT_DATE_FORMAT)
    if console and not any(isinstance(handler, logging.StreamHandler) and not isinstance(handler, logging.FileHandler) for handler in logger.handlers):
        stream_handler = logging.StreamHandler(sys.stdout)
        stream_handler.setLevel(resolved_level)
        stream_handler.setFormatter(formatter)
        logger.addHandler(stream_handler)

    if log_file is not None:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        normalized = path.resolve()
        has_file = any(isinstance(handler, logging.FileHandler) and Path(handler.baseFilename).resolve() == normalized for handler in logger.handlers)
        if not has_file:
            file_handler = logging.FileHandler(path, encoding="utf-8")
            file_handler.setLevel(resolved_level)
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)

    return logger


def log_progress(logger: logging.Logger, completed: int, total: int, message: str = "Progress") -> None:
    """Emit a consistent percentage message for callers without tqdm."""
    percentage = 100.0 * completed / total if total else 100.0
    logger.info("%s: %d/%d (%.1f%%)", message, completed, total, percentage)
