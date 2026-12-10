"""Persistence of named models (model + pipeline + metadata + report) on a shared volume."""
from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from .errors import ConflictError, InvalidInput, NotFoundError
from .features import FeaturePipeline
from .models import BaseModel, load_model

NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_\-]{0,63}$")


@dataclass
class ModelBundle:
    meta: dict
    model: BaseModel
    pipeline: FeaturePipeline

    @property
    def feature_names(self) -> list[str]:
        return self.meta["feature_names"]

    def score_table(self, table) -> np.ndarray:
        scaled = self.pipeline.scale(table.X)
        return self.score_scaled(scaled)

    def score_scaled(self, scaled: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(scaled[self.feature_names].values.astype(np.float32))


class ModelStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, ModelBundle] = {}
        self._lock = threading.RLock()

    def _dir(self, name: str) -> Path:
        if not NAME_RE.match(name or ""):
            raise InvalidInput("model name must match [A-Za-z0-9][A-Za-z0-9_-]{0,63}")
        return self.root / name

    def exists(self, name: str) -> bool:
        return (self._dir(name) / "meta.json").exists()

    def save(self, name: str, meta: dict, model: BaseModel, pipeline: FeaturePipeline, report: dict,
             overwrite: bool = False) -> None:
        final = self._dir(name)
        with self._lock:
            if final.exists() and not overwrite:
                raise ConflictError(f"model '{name}' already exists (use overwrite=true)")
            tmp = self.root / f".tmp-{uuid.uuid4().hex}"
            tmp.mkdir(parents=True)
            try:
                model.save(tmp / "model.joblib")
                joblib.dump(pipeline, tmp / "pipeline.joblib", compress=3)
                (tmp / "meta.json").write_text(json.dumps(meta, indent=2))
                (tmp / "report.json").write_text(json.dumps(report))
                if final.exists():
                    shutil.rmtree(final)
                tmp.rename(final)
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            self._cache.pop(name, None)

    def list_meta(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*/meta.json")):
            try:
                out.append(json.loads(p.read_text()))
            except (OSError, json.JSONDecodeError):
                continue
        return sorted(out, key=lambda m: m.get("created_at", ""), reverse=True)

    def get_meta(self, name: str) -> dict:
        p = self._dir(name) / "meta.json"
        if not p.exists():
            raise NotFoundError(f"model '{name}' not found")
        return json.loads(p.read_text())

    def get_report(self, name: str) -> dict:
        self.get_meta(name)
        return json.loads((self._dir(name) / "report.json").read_text())

    def load(self, name: str) -> ModelBundle:
        with self._lock:
            if name in self._cache:
                return self._cache[name]
            meta = self.get_meta(name)
            d = self._dir(name)
            bundle = ModelBundle(meta, load_model(meta["model_type"], d / "model.joblib"),
                                 joblib.load(d / "pipeline.joblib"))
            self._cache[name] = bundle
            return bundle

    def delete(self, name: str) -> None:
        with self._lock:
            self.get_meta(name)
            shutil.rmtree(self._dir(name))
            self._cache.pop(name, None)
