"""FastAPI application factory."""
from __future__ import annotations

import logging
from contextlib import asynccontextmanager
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from .api.deps import AppState
from .api.routes import router
from .config import Settings, get_settings
from .core.errors import AppError
from .core.service import DatasetService
from .core.store import ModelStore
from .logging_config import setup_logging

log = logging.getLogger("bbc.http")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    setup_logging(settings.log_level)
    state = AppState(settings=settings, dataset=DatasetService(settings), store=ModelStore(settings.models_dir))

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:  # load the corpus once; a failure is reported per request, not fatal
            state.dataset.corpus
        except AppError as exc:
            log.warning("dataset not available at startup: %s", exc.detail)
        yield

    app = FastAPI(title="BBC Extractive Summarization API", version=settings.version, lifespan=lifespan,
                  description="Sentence-importance models, FAISS de-duplication and ROUGE evaluation.")
    app.state.app_state = state

    @app.middleware("http")
    async def access_log(request: Request, call_next):
        rid = request.headers.get("x-request-id", uuid.uuid4().hex[:12])
        t0 = time.perf_counter()
        try:
            response = await call_next(request)
        except Exception:
            log.exception("unhandled error", extra={"extra_fields": {"request_id": rid, "path": request.url.path}})
            response = JSONResponse({"detail": "internal server error", "code": "internal_error"}, status_code=500)
        response.headers["x-request-id"] = rid
        log.info("request", extra={"extra_fields": dict(
            request_id=rid, method=request.method, path=request.url.path, status=response.status_code,
            duration_ms=round((time.perf_counter() - t0) * 1000, 1))})
        return response

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError):
        return JSONResponse({"detail": exc.detail, "code": exc.code}, status_code=exc.status_code)

    @app.exception_handler(RequestValidationError)
    async def _validation(_: Request, exc: RequestValidationError):
        errs = [{"loc": list(e["loc"]), "msg": e["msg"]} for e in exc.errors()]
        return JSONResponse({"detail": errs, "code": "validation_error"}, status_code=422)

    app.include_router(router)
    return app


app = create_app()
