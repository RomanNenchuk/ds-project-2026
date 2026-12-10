"""FastAPI application: REST interface of the real-estate price ML service.

Run from the ``app_ml_rest_api`` directory:  uvicorn api.main:app --reload --port 8000
"""
from __future__ import annotations

import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from api import config
from api.model_service import ModelService, ServiceError
from api.resources import system_resources
from api.schemas import (
    AggregateRequest, BatchPredictRequest, BatchPredictResponse, GenerateDataRequest, HealthResponse,
    PredictRequest, PredictResponse, SensitivityRequest, SensitivityResponse, TrainRequest, TrainResponse,
)

logging.basicConfig(level=config.LOG_LEVEL, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("ml_api")
_QUIET_PATHS = {"/logs", "/system/resources"}   # polled by the UI; not recorded in the call log


def get_service(request: Request) -> ModelService:
    """FastAPI dependency returning the service stored in ``app.state``."""
    return request.app.state.service


def create_app(data_path: Optional[Path] = None, model_path: Optional[Path] = None) -> FastAPI:
    """Application factory (paths are overridable for tests)."""

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        svc = ModelService(data_path or config.DATA_PATH, model_path or config.MODEL_PATH, config.RANDOM_STATE)
        app.state.service = svc
        app.state.call_log = deque(maxlen=300)
        loaded = svc.load_model_from_disk()
        logger.info("API started | model_loaded=%s | dataset=%s", loaded, svc.data_path)
        yield
        logger.info("API shutting down")

    app = FastAPI(title="Real Estate Price ML API", version="1.0.0", lifespan=lifespan)

    @app.middleware("http")
    async def log_calls(request: Request, call_next):
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
            status = response.status_code
        except Exception:
            status = 500
            raise
        finally:
            if request.url.path not in _QUIET_PATHS and hasattr(request.app.state, "call_log"):
                request.app.state.call_log.append({
                    "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                    "method": request.method, "path": request.url.path, "status": status,
                    "duration_ms": round((time.perf_counter() - t0) * 1000, 1)})
        return response

    @app.exception_handler(ServiceError)
    async def service_error_handler(_: Request, exc: ServiceError):
        logger.warning("%s: %s", type(exc).__name__, exc)
        return JSONResponse(status_code=exc.status_code, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def unhandled_handler(_: Request, exc: Exception):
        logger.exception("Unhandled error")
        return JSONResponse(status_code=500, content={"detail": f"Internal server error: {exc}"})

    # ------------------------------------------------------------- service
    @app.get("/health", response_model=HealthResponse, tags=["service"])
    def health(svc: ModelService = Depends(get_service)):
        """Service status and whether a trained model / dataset is available."""
        return HealthResponse(status="ok", model_available=svc.has_model, dataset_available=svc.dataset_available)

    @app.get("/system/resources", tags=["service"])
    def resources():
        """CPU / RAM / GPU usage of the API host."""
        return system_resources()

    @app.get("/logs", tags=["service"])
    def logs(request: Request, limit: int = 100):
        """Most recent API calls (newest first)."""
        return list(request.app.state.call_log)[::-1][:limit]

    @app.get("/schema", tags=["service"])
    def schema(svc: ModelService = Depends(get_service)):
        """Feature schema, categorical options, defaults and available model types."""
        return svc.schema()

    # ---------------------------------------------------------------- data
    @app.get("/data/summary", tags=["data"])
    def data_summary(svc: ModelService = Depends(get_service)):
        """Dataset summary (rows, columns, missing values, price stats). Generates default data on first use."""
        return svc.data_summary()

    @app.get("/data/sample", tags=["data"])
    def data_sample(n: int = 3000, svc: ModelService = Depends(get_service)):
        """Random sample of dataset rows (for EDA / plots)."""
        return svc.data_sample(max(1, min(n, 20000)))

    @app.post("/data/generate", tags=["data"])
    def data_generate(req: GenerateDataRequest, svc: ModelService = Depends(get_service)):
        """Generate synthetic data with the original generator and make it the active dataset."""
        return svc.generate_dataset(req.n, req.seed)

    @app.post("/data/upload", tags=["data"])
    def data_upload(file: UploadFile = File(...), svc: ModelService = Depends(get_service)):
        """Upload a CSV (same columns as the generated dataset) as the active dataset."""
        return svc.save_uploaded_csv(file.file.read())

    # --------------------------------------------------------------- model
    @app.get("/model/info", tags=["model"])
    def model_info(svc: ModelService = Depends(get_service)):
        """Model status, configuration, feature names and training metadata."""
        return svc.model_info()

    @app.get("/model/importance", tags=["model"])
    def model_importance(grouped: bool = True, svc: ModelService = Depends(get_service)):
        """Feature importances (grouped by original feature, or raw post-encoding)."""
        return svc.importance(grouped)

    @app.get("/model/validate", tags=["model"])
    def model_validate(svc: ModelService = Depends(get_service)):
        """Evaluate the active model on the full dataset: metrics, residuals, actual-vs-predicted samples."""
        return svc.validate_on_dataset()

    @app.post("/train", response_model=TrainResponse, tags=["model"])
    def train(req: TrainRequest, svc: ModelService = Depends(get_service)):
        """Train the selected model (random_forest | xgboost | lightgbm), persist it and return metrics."""
        return svc.train(req)

    # ----------------------------------------------------------- inference
    @app.post("/predict", response_model=PredictResponse, tags=["inference"])
    def predict(req: PredictRequest, svc: ModelService = Depends(get_service)):
        """Predict the price of one property."""
        return svc.predict_one(req.features)

    @app.post("/predict/batch", response_model=BatchPredictResponse, tags=["inference"])
    def predict_batch(req: BatchPredictRequest, svc: ModelService = Depends(get_service)):
        """Predict prices for many properties (order preserved)."""
        return svc.predict_many(req.records)

    @app.post("/predict/sensitivity", response_model=SensitivityResponse, tags=["inference"])
    def predict_sensitivity(req: SensitivityRequest, svc: ModelService = Depends(get_service)):
        """Vary one feature while holding the others fixed."""
        return svc.sensitivity(req.feature, req.base_values, req.n_points)

    # ----------------------------------------------------------- analytics
    @app.get("/analytics/pca", tags=["analytics"])
    def analytics_pca(n_components: int = Query(2, ge=2, le=10), svc: ModelService = Depends(get_service)):
        """PCA of the numerical features: explained variance + 2-D projection sample (no trained model needed)."""
        return svc.pca(n_components)

    @app.post("/analytics/aggregate", tags=["analytics"])
    def analytics_aggregate(req: AggregateRequest, svc: ModelService = Depends(get_service)):
        """Actual vs predicted price aggregated by a categorical column."""
        return svc.aggregate(req.group_by)

    return app


app = create_app()
