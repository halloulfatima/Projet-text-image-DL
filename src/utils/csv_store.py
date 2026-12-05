"""Safe append and query helpers for experiment CSV files."""

from __future__ import annotations

import csv
import logging
import os
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


def read_rows(path: str | Path) -> list[dict[str, str]]:
    """Read CSV rows, returning an empty list only when the file does not exist."""
    csv_path = Path(path)
    if not csv_path.exists():
        return []
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


def append_row(path: str | Path, row: dict[str, Any], fieldnames: list[str]) -> None:
    """Append one row, writing a header when creating a CSV."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not csv_path.exists() or csv_path.stat().st_size == 0
    with csv_path.open("a", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="raise")
        if write_header:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fieldnames})
        file.flush()
        os.fsync(file.fileno())
    LOGGER.debug("Appended a row to %s", csv_path)


def upsert_row(
    path: str | Path,
    row: dict[str, Any],
    fieldnames: list[str],
    key_fields: list[str],
) -> None:
    """Atomically replace a matching record or append a new record."""
    csv_path = Path(path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    key = tuple(str(row.get(field, "")) for field in key_fields)
    retained = [
        existing for existing in read_rows(csv_path)
        if tuple(str(existing.get(field, "")) for field in key_fields) != key
    ]
    temporary_path = csv_path.with_suffix(csv_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="raise")
        writer.writeheader()
        writer.writerows(retained)
        writer.writerow({field: row.get(field, "") for field in fieldnames})
        file.flush()
        os.fsync(file.fileno())
    os.replace(temporary_path, csv_path)
