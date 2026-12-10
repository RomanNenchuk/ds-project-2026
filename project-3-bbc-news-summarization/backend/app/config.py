"""Runtime configuration, read from environment variables."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path


def _bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


@dataclass(frozen=True)
class Settings:
    data_dir: Path = Path("/data")
    models_dir: Path = Path("/models")
    dataset_url: str | None = None      # optional zip with the BBC News Summary dataset
    allow_sample: bool = True           # fall back to a synthetic demo corpus
    max_docs: int | None = None         # cap corpus size (quick experiments)
    split_seed: int = 42
    val_size: float = 0.15
    test_size: float = 0.15
    label_threshold: float = 0.5        # ROUGE-1 F1 needed to align a source sentence
    default_sim_threshold: float = 0.70
    n_jobs: int = 2
    log_level: str = "INFO"
    version: str = "1.0.0"


@lru_cache
def get_settings() -> Settings:
    max_docs = os.getenv("BBC_MAX_DOCS")
    return Settings(
        data_dir=Path(os.getenv("BBC_DATA_DIR", "/data")),
        models_dir=Path(os.getenv("MODELS_DIR", "/models")),
        dataset_url=os.getenv("BBC_DATASET_URL") or None,
        allow_sample=_bool("BBC_ALLOW_SAMPLE", True),
        max_docs=int(max_docs) if max_docs else None,
        split_seed=int(os.getenv("SPLIT_SEED", "42")),
        label_threshold=float(os.getenv("LABEL_THRESHOLD", "0.5")),
        n_jobs=int(os.getenv("N_JOBS", "2")),
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
    )
