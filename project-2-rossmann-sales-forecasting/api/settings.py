"""Paths and constants. Everything is resolved relative to the project folder, not the CWD."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

try:  # optional: read a local .env file
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env")
except ImportError:  # pragma: no cover
    pass

SEED = 42
VALIDATION_CUTOFF = "2015-04-01"  # test file: before = validation, from = test


def _resolve(value: str | None, default: Path) -> Path:
    path = Path(value) if value else default
    return path if path.is_absolute() else (PROJECT_DIR / path).resolve()


def get_data_dir() -> Path:
    return _resolve(os.getenv("DATA_DIR"), PROJECT_DIR / "data")


def get_models_dir() -> Path:
    return _resolve(os.getenv("MODELS_DIR"), PROJECT_DIR / "models")
