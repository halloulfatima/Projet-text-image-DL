"""Consistent application logging setup."""

import logging


def configure_logging(level: int = logging.INFO) -> None:
    """Configure console logging once for command-line and notebook workflows."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
