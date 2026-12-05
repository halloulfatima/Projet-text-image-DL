"""Git version identification for experiment records."""

import logging
import subprocess
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def code_version(config: dict[str, Any], cwd: str | Path | None = None) -> str:
    """Return the current commit hash, or the configured explicit fallback."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except (OSError, subprocess.SubprocessError) as error:
        fallback = str(config["project"]["code_version_fallback"])
        LOGGER.warning("Could not resolve Git commit (%s); recording %s", error, fallback)
        return fallback
