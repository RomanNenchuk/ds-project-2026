"""FastAPI microservice. Run from the project folder:  uvicorn api.main:app --port 8000

Endpoints are plain ``def`` (not ``async``) so FastAPI runs them in a thread pool; a long
training request therefore does not block ``/health``.
"""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from . import schemas
from .service import ModelService, ServiceError
from .settings import get_data_dir, get_models_dir

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
logger = logging.getLogger("api")


def create_app(data_dir: Path | None = None, models_dir: Path | None = None) -> FastAPI:
    service = ModelService(data_dir or get_data_dir(), models_dir or get_models_dir())

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        service.load_saved_models()  # saved models survive a restart
        yield

    app = FastAPI(title="Rossmann sales forecasting service", version="1.0", lifespan=lifespan)
    app.state.service = service

    @app.exception_handler(ServiceError)
    async def service_error_handler(request: Request, exc: ServiceError):
        return JSONResponse(status_code=exc.status_code, content={"detail": exc.detail})

    @app.get("/health", response_model=schemas.HealthResponse)
    def health():
        return {"status": "ok", "models": service.model_names()}

    @app.get("/data/info")
    def data_info():
        return service.data_info()

    @app.post("/train", response_model=schemas.ModelDetail)
    def train(req: schemas.TrainRequest):
        return service.train(req)

    @app.get("/models", response_model=list[schemas.ModelSummary])
    def list_models():
        return service.list_models()

    @app.get("/models/{name}", response_model=schemas.ModelDetail)
    def get_model(name: str):
        return service.get_model(name)

    @app.delete("/models/{name}")
    def delete_model(name: str):
        service.delete_model(name)
        return {"deleted": name}

    @app.post("/predict", response_model=schemas.PredictResponse)
    def predict(req: schemas.PredictRequest):
        return service.predict_items(req.model, [req])[0]

    @app.post("/predict/batch", response_model=schemas.BatchPredictResponse)
    def predict_batch(req: schemas.BatchPredictRequest):
        return {"model": req.model, "predictions": service.predict_items(req.model, req.items)}

    @app.post("/forecast", response_model=schemas.ForecastResponse)
    def forecast(req: schemas.ForecastRequest):
        return service.forecast(req)

    return app


app = create_app()
