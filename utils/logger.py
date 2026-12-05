"""Configure centralized rotating application logging."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path


def setup_logger() -> logging.Logger:
    """
    Configure centralized application logging.
    """

    log_directory = Path(__file__).resolve().parent.parent / "logs"

    logger = logging.getLogger("SmartPromptGuardian")
    logger.setLevel(logging.INFO)

    # Prevent duplicate handlers
    if logger.handlers:
        return logger

    log_file = log_directory / "application.log"
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )

    try:
        log_directory.mkdir(exist_ok=True)
        file_handler = RotatingFileHandler(
            log_file,
            maxBytes=1_000_000,
            backupCount=3,
            encoding="utf-8",
        )
    except OSError as exc:
        fallback_handler = logging.StreamHandler()
        fallback_handler.setFormatter(formatter)
        logger.addHandler(fallback_handler)
        logger.warning(
            "File logging unavailable; using console logging (error type: %s)",
            type(exc).__name__,
        )
        return logger

    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    return logger
