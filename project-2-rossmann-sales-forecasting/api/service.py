"""Service layer: training, persistence, inference. No FastAPI imports here."""
from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .data import DataBundle, DataError, load_bundle
from .features import (ALL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, StoreStats, UnknownStoreError,
                       build_features, validate_features)
from .metrics import compute_metrics
from .models import (PARAM_SPECS, BaseSalesModel, DependencyMissing, create_model, load_model,
                     predict_sales, validate_params)
from .schemas import ForecastRequest, StoreDayInput, TrainRequest
from .settings import SEED, VALIDATION_CUTOFF

logger = logging.getLogger(__name__)

NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,60}$")
MAX_FORECAST_DAYS = 400
SAMPLE_SIZE = 2000  # points kept for the actual-vs-predicted scatter


class ServiceError(Exception):
    """An error that maps directly to an HTTP status code."""

    def __init__(self, status_code: int, detail: str) -> None:
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail


@dataclass
class LoadedModel:
    name: str
    model: BaseSalesModel
    stats: StoreStats
    meta: dict[str, Any]


def _jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (np.floating, float)):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


class ModelService:
    def __init__(self, data_dir: Path, models_dir: Path) -> None:
        self.data_dir = Path(data_dir)
        self.models_dir = Path(models_dir)
        self._bundle: DataBundle | None = None
        self._models: dict[str, LoadedModel] = {}
        self._data_lock = threading.Lock()
        self._train_lock = threading.Lock()

    # ------------------------------------------------------------------ data
    @property
    def bundle(self) -> DataBundle:
        with self._data_lock:
            if self._bundle is None:
                try:
                    self._bundle = load_bundle(self.data_dir)
                except DataError as exc:
                    raise ServiceError(500, str(exc)) from exc
            return self._bundle

    def data_info(self) -> dict[str, Any]:
        b = self.bundle
        return {
            "stores": sorted(int(s) for s in b.train_all["Store"].unique()),
            "train_range": [b.train_all["Date"].min().date().isoformat(), b.train_all["Date"].max().date().isoformat()],
            "test_range": [b.test_all["Date"].min().date().isoformat(), b.test_all["Date"].max().date().isoformat()],
            "validation_cutoff": VALIDATION_CUTOFF,
            "rows": {"train": len(b.train_all), "test": len(b.test_all), "train_open": len(b.train_open),
                     "validation_open": len(b.val_open), "holdout_open": len(b.holdout_open)},
            "features": {"numeric": NUMERIC_FEATURES, "categorical": CATEGORICAL_FEATURES, "default": ALL_FEATURES},
            "models": PARAM_SPECS,
            "state_holiday_values": ["0", "a", "b", "c"],
            "seed": SEED,
        }

    # ------------------------------------------------------------------ registry
    def load_saved_models(self) -> None:
        """Load every saved model from disk (called on service startup)."""
        self.models_dir.mkdir(parents=True, exist_ok=True)
        for directory in sorted(p for p in self.models_dir.iterdir() if p.is_dir()):
            meta_path = directory / "meta.json"
            if not meta_path.exists():
                continue
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                model = load_model(meta["kind"], directory)
                stats = joblib.load(directory / "stats.joblib")
                self._models[meta["name"]] = LoadedModel(meta["name"], model, stats, meta)
                logger.info("Loaded model '%s' (%s)", meta["name"], meta["kind"])
            except Exception:  # a broken artifact must not stop the service
                logger.exception("Could not load model from %s", directory)

    def model_names(self) -> list[str]:
        return sorted(self._models)

    def _entry(self, name: str) -> LoadedModel:
        if not self._models:
            raise ServiceError(409, "No trained model yet. Train one first (POST /train).")
        if name not in self._models:
            raise ServiceError(404, f"Unknown model '{name}'. Available: {self.model_names()}")
        return self._models[name]

    def list_models(self) -> list[dict[str, Any]]:
        heavy = ("learning_curve", "feature_importance", "test_sample")
        return [{k: v for k, v in e.meta.items() if k not in heavy} for e in self._models.values()]

    def get_model(self, name: str) -> dict[str, Any]:
        if name not in self._models:
            raise ServiceError(404, f"Unknown model '{name}'. Available: {self.model_names()}")
        return self._models[name].meta

    def delete_model(self, name: str) -> None:
        if name not in self._models:
            raise ServiceError(404, f"Unknown model '{name}'. Available: {self.model_names()}")
        del self._models[name]
        shutil.rmtree(self.models_dir / name, ignore_errors=True)

    # ------------------------------------------------------------------ training
    def train(self, req: TrainRequest) -> dict[str, Any]:
        kind = req.model_type
        try:
            features = validate_features(req.features)
            params = validate_params(kind, req.params)
        except ValueError as exc:
            raise ServiceError(422, str(exc)) from exc
        name = req.name or f"{kind}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        if not NAME_RE.match(name):
            raise ServiceError(422, "Model name must be 1-60 characters: letters, digits, '_' or '-'.")
        if not self._train_lock.acquire(blocking=False):
            raise ServiceError(409, "Another training is already running. Wait for it to finish.")
        try:
            if name in self._models:
                raise ServiceError(409, f"A model named '{name}' already exists. Pick another name or delete it.")
            return self._train_locked(name, kind, features, params)
        finally:
            self._train_lock.release()

    def _train_locked(self, name: str, kind: str, features: list[str], params: dict[str, Any]) -> dict[str, Any]:
        b = self.bundle
        stats = StoreStats.fit(b.train_all)  # training period only -> no leakage into 2015
        splits = {
            "train": build_features(b.train_open, stats),
            "validation": build_features(b.val_open, stats),
            "test": build_features(b.holdout_open, stats),
        }
        for split, frame in splits.items():
            if frame.empty:
                raise ServiceError(500, f"The {split} split has no open-day rows; check the data files.")
        model = create_model(kind, features, params, SEED)
        logger.info("Training %s '%s' on %d rows", kind, name, len(splits["train"]))
        t0 = time.perf_counter()
        try:
            curve = model.fit(splits["train"], splits["validation"])
        except DependencyMissing as exc:
            raise ServiceError(503, str(exc)) from exc
        seconds = time.perf_counter() - t0

        metrics, baseline = {}, {}
        for split, frame in splits.items():
            metrics[split] = compute_metrics(frame["Sales"], predict_sales(model, frame))
            baseline[split] = compute_metrics(frame["Sales"], stats.baseline_predict(frame))

        test = splits["test"]
        idx = np.random.default_rng(SEED).choice(len(test), size=min(SAMPLE_SIZE, len(test)), replace=False)
        sample = test.iloc[idx]
        meta = {
            "name": name, "kind": kind, "features": features, "params": params,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "train_seconds": round(seconds, 2), "n_train_rows": int(len(splits["train"])),
            "metrics": metrics, "baseline_metrics": baseline,
            "learning_curve": curve, "feature_importance": model.feature_importance(),
            "test_sample": {"actual": sample["Sales"].astype(float).tolist(),
                            "predicted": predict_sales(model, sample).tolist()},
        }
        meta = _jsonable(meta)

        directory = self.models_dir / name
        try:
            model.save(directory)
            joblib.dump(stats, directory / "stats.joblib")
            (directory / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        except Exception:
            shutil.rmtree(directory, ignore_errors=True)
            raise
        self._models[name] = LoadedModel(name, model, stats, meta)
        logger.info("Trained '%s' in %.1fs: test WAPE=%s", name, seconds, metrics["test"]["wape"])
        return meta

    # ------------------------------------------------------------------ inference
    def predict_frame(self, entry: LoadedModel, frame: pd.DataFrame) -> np.ndarray:
        """frame needs Store, Date, Promo, SchoolHoliday, StateHoliday, Open. Closed days -> 0."""
        try:
            feats = build_features(frame.reset_index(drop=True), entry.stats)
        except UnknownStoreError as exc:
            raise ServiceError(422, str(exc)) from exc
        out = np.zeros(len(feats))
        is_open = (feats["Open"].to_numpy() == 1)
        if is_open.any():
            out[is_open] = predict_sales(entry.model, feats.loc[is_open])
        return out

    @staticmethod
    def _items_frame(items: list[StoreDayInput]) -> pd.DataFrame:
        return pd.DataFrame({
            "Store": [i.store for i in items], "Date": pd.to_datetime([i.date for i in items]),
            "Promo": [i.promo for i in items], "SchoolHoliday": [i.school_holiday for i in items],
            "StateHoliday": [i.state_holiday for i in items], "Open": [i.open for i in items],
        })

    def predict_items(self, model_name: str, items: list[StoreDayInput]) -> list[dict[str, Any]]:
        entry = self._entry(model_name)
        sales = self.predict_frame(entry, self._items_frame(items))
        return [{"model": model_name, "store": i.store, "date": i.date, "open": i.open, "sales": float(s)}
                for i, s in zip(items, sales)]

    def forecast(self, req: ForecastRequest) -> dict[str, Any]:
        entry = self._entry(req.model)
        start, end = pd.Timestamp(req.start_date), pd.Timestamp(req.end_date)
        if end < start:
            raise ServiceError(422, "end_date must not be before start_date.")
        if (end - start).days + 1 > MAX_FORECAST_DAYS:
            raise ServiceError(422, f"Date range too long (max {MAX_FORECAST_DAYS} days).")
        stores = sorted(set(req.stores))

        if req.scenario is None:  # ---- holdout: real 2015 inputs, actuals available
            test = self.bundle.test_all
            lo, hi = test["Date"].min(), test["Date"].max()
            if start < lo or end > hi:
                raise ServiceError(422, f"Holdout forecasts must stay within {lo.date()} .. {hi.date()}.")
            unknown = sorted(set(stores) - set(int(s) for s in test["Store"].unique()))
            if unknown:
                raise ServiceError(422, f"Unknown store(s) {unknown}.")
            mask = test["Store"].isin(stores) & (test["Date"] >= start) & (test["Date"] <= end)
            frame = test.loc[mask, ["Store", "Date", "Promo", "SchoolHoliday", "StateHoliday", "Open", "Sales"]].copy()
            mode = "holdout"
        else:  # ---- scenario: user-defined inputs, calendar features come from the dates
            sc = req.scenario
            dates = pd.date_range(start, end)
            frame = pd.DataFrame([(s, d) for s in stores for d in dates], columns=["Store", "Date"])
            frame["Promo"], frame["SchoolHoliday"] = sc.promo, sc.school_holiday
            frame["StateHoliday"], frame["Open"] = sc.state_holiday, sc.open
            for ov in sc.overrides:
                day = pd.Timestamp(ov.date)
                if not start <= day <= end:
                    raise ServiceError(422, f"Override date {ov.date} is outside the forecast range.")
                rows = frame["Date"] == day
                for col, value in (("Promo", ov.promo), ("SchoolHoliday", ov.school_holiday),
                                   ("StateHoliday", ov.state_holiday), ("Open", ov.open)):
                    if value is not None:
                        frame.loc[rows, col] = value
            mode = "scenario"

        frame = frame.reset_index(drop=True)
        frame["forecast"] = self.predict_frame(entry, frame)
        metrics = self._holdout_metrics(frame) if mode == "holdout" else None
        rows_out = [
            {"store": int(r.Store), "date": r.Date.date(), "open": int(r.Open), "forecast": round(float(r.forecast), 2),
             "actual": float(r.Sales) if mode == "holdout" else None}
            for r in frame.itertuples()
        ]
        return {"model": req.model, "mode": mode, "forecasts": rows_out, "metrics": _jsonable(metrics)}

    @staticmethod
    def _holdout_metrics(frame: pd.DataFrame) -> dict[str, Any]:
        open_days = frame[frame["Open"] == 1]
        per_store = {int(s): compute_metrics(g["Sales"], g["forecast"]) for s, g in open_days.groupby("Store")}
        daily = frame.groupby("Date")[["Sales", "forecast"]].sum()  # aggregated total over selected stores
        return {"per_store": per_store, "total": compute_metrics(daily["Sales"], daily["forecast"])}
