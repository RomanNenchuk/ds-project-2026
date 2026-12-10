"""Configuration for the ML microservice (paths and env-driven settings)."""
from __future__ import annotations

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]   # project root (contains api/, ml_core/, data/, models/)

DATA_DIR = Path(os.getenv("DATA_DIR", PROJECT_DIR / "data"))
MODEL_DIR = Path(os.getenv("MODEL_DIR", PROJECT_DIR / "models"))
DATA_PATH = Path(os.getenv("DATA_PATH", DATA_DIR / "properties.csv"))
MODEL_PATH = MODEL_DIR / "active_model.joblib"

RANDOM_STATE = 42
MAX_BATCH_SIZE = int(os.getenv("MAX_BATCH_SIZE", "10000"))
PLOT_SAMPLE_SIZE = 3000   # max points returned for scatter plots
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
