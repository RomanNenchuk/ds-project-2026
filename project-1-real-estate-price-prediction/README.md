# Real Estate Price Prediction — REST microservice pipeline

Microservice version of the Streamlit real-estate price prediction POC: a FastAPI ML service, a Streamlit frontend and a
Jupyter client, all communicating over REST and runnable with Docker Compose.

## Architecture

```
            ┌──────────────────────────── docker compose network ───────────────────────────┐
 browser ─► │ streamlit (8501)  ── REST/JSON (http://api:8000) ──►  api (8000) FastAPI       │
            │ streamlit_app/                                        api/ + ml_core/          │
            └───────────────────────────────────────────────────────┬────────────────────────┘
 notebook ── REST (http://localhost:8000) ────────────────────────► │
                                                                    ▼
                                            ./models/active_model.joblib  ·  ./data/properties.csv  (host volumes)
```

* **streamlit** and the **notebook** are pure REST clients. They never import `sklearn`, `ml_core` or the model.
* **api** is a separate container/process that owns the dataset and the model. The model lives in a `ModelService`
  instance stored in `app.state` (no module-level mutable model). Inference uses the same fitted
  `Pipeline(preprocessor, model)` that was trained, so transformations are identical by construction. The whole pipeline
  (imputers, scaler, one-hot encoder, model) is persisted in one joblib artifact and reloaded on startup.
* **ml_core/** is the ML logic (preprocessing, training, validation, metrics, analytics, synthetic data generator) ported from
  the original application. The project is fully self-contained and has no dependency on the original repository.
* Each service has its own image and its own dependency list (`requirements-api.txt`, `requirements-ui.txt`).

## Directory structure

```
project-1-real-estate-price-prediction/
├── api/               main.py (endpoints) · schemas.py (Pydantic) · model_service.py · config.py · resources.py
├── ml_core/           ML logic: preprocessing/ training/ prediction/ analytics/ data_generation/ generate_data.py config.py
├── .streamlit/        config.toml (light theme; Streamlit reads it from the directory you run `streamlit run` in)
├── streamlit_app/     app.py (UI) · eda.py (EDA tab) · theme.py (Plotly light theme) · api_client.py (REST client)
├── notebooks/         real_estate_api_client.ipynb
├── data/              properties.csv (generated on first use / upload)      <- mounted into the api container
├── models/            active_model.joblib (trained artifact)                <- mounted into the api container
├── tests/             conftest.py · test_api.py · test_model_service.py
├── Dockerfile.api · Dockerfile.streamlit · docker-compose.yml · .dockerignore
├── requirements.txt (all, local dev) · requirements-api.txt · requirements-ui.txt · .env.example
```

## Run with Docker (recommended)

```bash
cd project-1-real-estate-price-prediction
docker compose up --build          # first start builds both images
# Streamlit UI:  http://localhost:8501     API docs: http://localhost:8000/docs
docker compose logs -f api         # API logs
docker compose down                # stop (model and data stay in ./models and ./data)
```

Streamlit starts only after the API healthcheck (`GET /health`) passes.

## Run locally (without Docker)

```bash
cd project-1-real-estate-price-prediction
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

uvicorn api.main:app --reload --port 8000        # terminal 1
streamlit run streamlit_app/app.py               # terminal 2
jupyter notebook notebooks/real_estate_api_client.ipynb   # terminal 3 (API must be running)
pytest                                           # tests, no running server needed
```

> **Theme:** the UI is light regardless of the OS setting (`.streamlit/config.toml`). Run `streamlit run` from the project root so the file is found; the Docker image already includes it.

## Configuration (environment variables)

| Variable | Default | Used by |
|---|---|---|
| `API_URL` | `http://127.0.0.1:8000` (compose: `http://api:8000`) | Streamlit, notebook |
| `API_TIMEOUT` / `API_TRAIN_TIMEOUT` | `30` / `900` sec | Streamlit |
| `LOG_LEVEL` | `INFO` | API |
| `MAX_BATCH_SIZE` | `10000` | API |
| `DATA_PATH`, `DATA_DIR`, `MODEL_DIR` | inside project | API |

The default dataset (20 000 synthetic rows, seed 42) is generated automatically on first use, or via `POST /data/generate`.

## API endpoints

| Method & path | Purpose |
|---|---|
| `GET /health` | status, `model_available`, `dataset_available` |
| `GET /schema` | features, kinds, allowed values, defaults, available models |
| `POST /train` | train `random_forest` \| `xgboost` \| `lightgbm`; body: `model_type`, `features`, `params`, `validation{method,test_size,n_splits}`; returns metrics, fold metrics, importances, validation samples |
| `GET /model/info` | model status, params, features, training metadata, artifact path |
| `GET /model/importance?grouped=true` | feature importances |
| `GET /model/validate` | metrics + residuals on the full dataset |
| `POST /predict` | one property → price |
| `POST /predict/batch` | many properties → prices (order preserved) |
| `POST /predict/sensitivity` | vary one feature, others fixed |
| `GET /analytics/pca?n_components=2` | PCA of numerical features (explained variance + 2-D projection); used by the EDA tab, no trained model needed |
| `POST /analytics/aggregate` | actual vs predicted by `city`/`state`/`property_type`/`condition`/`season_listed` |
| `GET /data/summary`, `GET /data/sample?n=` | dataset info / sample |
| `POST /data/generate` | generate synthetic data (`n`, `seed`) |
| `POST /data/upload` | upload CSV (same columns as generated data) |
| `GET /system/resources` | CPU / RAM / GPU (GPU via `nvidia-smi` if present) |
| `GET /logs` | recent API calls (shown in the Streamlit "API logs" tab) |

Status codes: `200` ok · `404` no dataset · `409` no trained model / training already running · `422` invalid input
(unknown feature, wrong type, invalid category, forbidden hyperparameter) · `501` model library not installed.

## curl examples

```bash
curl localhost:8000/health
curl -X POST localhost:8000/train -H 'Content-Type: application/json' \
     -d '{"model_type":"lightgbm","params":{"n_estimators":200},"validation":{"method":"kfold","n_splits":5}}'
curl localhost:8000/model/info
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' \
     -d '{"features":{"city":"Austin","property_type":"Single Family","condition":"Good","living_area_sqft":2200,"bedrooms":4,"has_pool":1}}'
curl -X POST localhost:8000/predict/batch -H 'Content-Type: application/json' \
     -d '{"records":[{"city":"Boston","living_area_sqft":1500},{"city":"Miami","living_area_sqft":1800}]}'
curl -X POST localhost:8000/predict/sensitivity -H 'Content-Type: application/json' -d '{"feature":"living_area_sqft","n_points":10}'
curl -X POST localhost:8000/data/generate -H 'Content-Type: application/json' -d '{"n":5000,"seed":7}'
```

Features omitted from a request are imputed exactly as during training (median / most frequent). Batch records must contain
every feature the active model was trained on (extra columns such as `price` are ignored).

## Where artifacts are stored

* Model + preprocessing + metadata: `models/active_model.joblib` (overwritten atomically after each successful training; reloaded at API startup).
* Dataset: `data/properties.csv`.

## Notes / limitations

* One active model at a time; training blocks other trainings (`409`) but not other requests.
* `/model/validate` scores the final model on data it was trained on (same as the original Analytics tab); honest estimates are the metrics returned by `/train`.
* No authentication; intended for local/internal use.
