"""Frontend settings. The frontend never imports the ML code; it only knows the API URL."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]

try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_DIR / ".env")
except ImportError:  # pragma: no cover
    pass


def _resolve(value: str | None, default: Path) -> Path:
    path = Path(value) if value else default
    return path if path.is_absolute() else (PROJECT_DIR / path).resolve()


API_URL = os.getenv("API_URL", "http://127.0.0.1:8000").rstrip("/")
DATA_DIR = _resolve(os.getenv("DATA_DIR"), PROJECT_DIR / "data")  # EDA reads the CSVs directly
REQUEST_TIMEOUT = 30        # seconds, normal calls
TRAIN_TIMEOUT = 3600        # seconds, training is a long synchronous request
