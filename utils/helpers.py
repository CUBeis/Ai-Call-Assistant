"""Utility helpers used across the project."""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from config import LOG_FILE_PATH


def ensure_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def load_json(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def save_json(path: Path, payload: Any) -> None:
    ensure_directory(path.parent)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, ensure_ascii=False, indent=2)


def setup_logging() -> None:
    ensure_directory(LOG_FILE_PATH.parent)
    logging.basicConfig(
        filename=str(LOG_FILE_PATH),
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        encoding="utf-8",
    )


def log_event(event: str, extra: dict[str, Any] | None = None) -> None:
    if extra is None:
        extra = {}
    logging.info("%s | %s", event, json.dumps(extra, ensure_ascii=False))


def utc_timestamp() -> str:
    return datetime.utcnow().isoformat(timespec="seconds")
