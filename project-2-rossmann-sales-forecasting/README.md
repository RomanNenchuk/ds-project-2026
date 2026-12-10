# Rossmann sales forecasting — demo pipeline

A teaching demo: explore Rossmann store sales, train a model (**Random Forest**, **LightGBM** or a **Keras MLP**),
compare models and forecast daily sales for each store.

## Architecture

```
 Streamlit app  ──REST──►  FastAPI service  ──►  models/  (saved artifacts)
 Notebook       ──REST──►  (training, persistence, inference)
      │
      └── EDA charts read the CSV files directly (the only thing the UI does without the API)
```

* `api/` – FastAPI microservice, a separate process. It owns training, persistence and inference.
  `data.py` (loading/splitting) · `features.py` (features, leakage rules, preprocessing) · `models.py` (3 models, one interface)
  · `metrics.py` · `service.py` (service layer) · `schemas.py` (Pydantic) · `main.py` (HTTP routes).
* `streamlit_app/` – frontend. Talks to the service only through `api_client.py`; never imports ML code.
  `views/eda.py` (5 tabs: overview, time, stores incl. treemap "store map", promo & holidays, relationships) ·
  `eda_stats.py` (pure pandas helpers, unit-tested) · `charts.py` (shared light Plotly template).
* `notebooks/client_demo.ipynb` – the same workflow using plain `requests`.
* `models/` – saved artifacts (one folder per model). `tests/` – fast tests on a tiny synthetic dataset.

### Key modelling rules
* Target `logSales`; forecasts are reported on the `Sales` scale (`expm1`).
* `Customers` is never a feature (leakage). `StateHoliday` is read as a string.
* Train on **open days only**; closed days (`Open == 0`) always forecast **0**.
* `logMonthSales` = log of the store's mean monthly total sales, computed from the **training period only**
  and stored with each model (`stats.joblib`). The naive baseline (store × weekday mean) uses the same training-only statistics.
* Time split, never shuffled: train = `rossm_train_df.csv` (2013–2014); `rossm_test_df.csv` (2015) is split into
  validation (< 2015-04-01, early stopping and learning curves) and test (≥ 2015-04-01, final metrics only).
* Calendar features (`weekday`, `monthday`, `month`) are always derived from `Date`.
* Preprocessing (`ColumnTransformer`: imputers + `OneHotEncoder(handle_unknown="ignore")`) is fitted on training data only and saved with the model.
* Seeds are fixed (42). RF uses `max_features=0.5` internally to keep one-hot data fast.
* MLP learning curve is MAE on the *standardised* target (the loss it optimises); LightGBM's is RMSE on `logSales`.

> **Is it a microservice architecture?** Strictly speaking: a two-service client/server split, not microservices.
> There is one backend service (training + inference + persistence in one process) and one UI, which is a normal and
> sensible design for this size. One coupling remains: the EDA page reads the CSV files directly, so both containers
> need the data folder. Moving EDA aggregates behind an API endpoint would remove that.

## Run with Docker (one command)

Put `rossm_train_df.csv` and `rossm_test_df.csv` in `./data` (or set `DATA_PATH` in `.env`), then from this folder:

```bash
docker compose up --build
```

* UI: http://localhost:8501 · API docs: http://localhost:8000/docs
* Two images: `Dockerfile.api` (FastAPI + scikit-learn + LightGBM + TensorFlow-CPU) and `Dockerfile.ui` (Streamlit + Plotly only — no ML libraries).
* The UI container starts only after the API health check passes and reaches it at `http://api:8000`.
* Trained models live in the named volume `models` and survive `docker compose down` (use `down -v` to wipe them).
* The first build downloads TensorFlow (~600 MB); later builds are cached.
* Tests: `docker compose run --rm --no-deps -v "$PWD/tests:/app/tests" -v "$PWD/pytest.ini:/app/pytest.ini" api sh -c "pip install -q pytest httpx && pytest"`

## Installation (without Docker)

Python 3.11+ (3.12 works). From this project folder (`requirements.txt` installs everything; Docker uses the slimmer `requirements-api.txt` / `requirements-ui.txt`):

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env               # Windows: copy .env.example .env
```

TensorFlow is required for the MLP. If it cannot be installed on your machine, Random Forest and LightGBM still work and
training an MLP returns HTTP 503 with a clear message.

### Data
Put `rossm_train_df.csv` and `rossm_test_df.csv` in a `data/` folder next to this project (or set `DATA_DIR`).
If you only have the raw Kaggle files (`train.csv`, `store.csv`):

```bash
python prepare_data.py --kaggle-dir /path/to/rossmann-store-sales --out-dir ./data
```

## Configuration (environment variables or `.env`)

| Variable | Default | Meaning |
|---|---|---|
| `DATA_DIR` | `./data` | folder with the two CSV files |
| `MODELS_DIR` | `models` | where artifacts are stored |
| `API_URL` | `http://127.0.0.1:8000` | where Streamlit and the notebook find the API |

Relative paths are resolved against this project folder, not the current directory.

## Running (always from this project folder)

```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000     # 1. API (terminal 1)
streamlit run streamlit_app/app.py                    # 2. UI  (terminal 2)
jupyter lab notebooks/client_demo.ipynb               # 3. notebook client (API must be running)
pytest                                                # 4. tests
```

Interactive API docs: http://127.0.0.1:8000/docs. Training is a plain synchronous request (the service keeps answering `/health` meanwhile).
Saved models are loaded when the service starts.

**Google Colab:** upload the folder and data, `pip install -r requirements.txt`, start the API in the background
(`!nohup uvicorn api.main:app --port 8000 > api.log 2>&1 &`) and run the notebook. Streamlit needs a tunnel on Colab, so the notebook is the easier route.
The pinned versions may conflict with Colab's preinstalled packages; if so, install the unpinned names instead.

## Endpoints

| Method & path | Purpose |
|---|---|
| `GET /health` | status and trained model names |
| `GET /data/info` | stores, date ranges, features, tunable parameters per model |
| `POST /train` | train and save a model; returns metadata, metrics, learning curve |
| `GET /models`, `GET /models/{name}`, `DELETE /models/{name}` | list / inspect / delete |
| `POST /predict`, `POST /predict/batch` | one or many store-days |
| `POST /forecast` | holdout (no `scenario`) or scenario forecast |

Errors: `404` unknown model · `409` no trained model yet / name already exists / training already running · `422` invalid input ·
`503` TensorFlow or LightGBM not installed · `500` data files missing.

```bash
curl http://127.0.0.1:8000/health
curl http://127.0.0.1:8000/data/info

curl -X POST http://127.0.0.1:8000/train -H "Content-Type: application/json" \
  -d '{"model_type":"lightgbm","name":"lgbm_demo","features":["Promo","Store","weekday","month","logMonthSales"],"params":{"num_leaves":50}}'

curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
  -d '{"model":"lgbm_demo","store":1,"date":"2015-08-05","promo":1,"school_holiday":0,"state_holiday":"0","open":1}'

curl -X POST http://127.0.0.1:8000/predict/batch -H "Content-Type: application/json" \
  -d '{"model":"lgbm_demo","items":[{"store":1,"date":"2015-08-05","promo":1},{"store":2,"date":"2015-08-05"}]}'

# holdout forecast (actuals + metrics returned)
curl -X POST http://127.0.0.1:8000/forecast -H "Content-Type: application/json" \
  -d '{"model":"lgbm_demo","stores":[1,2],"start_date":"2015-04-01","end_date":"2015-04-30"}'

# scenario forecast: promo on, one closed day
curl -X POST http://127.0.0.1:8000/forecast -H "Content-Type: application/json" \
  -d '{"model":"lgbm_demo","stores":[1],"start_date":"2015-08-03","end_date":"2015-08-09",
       "scenario":{"promo":1,"overrides":[{"date":"2015-08-05","open":0}]}}'

curl -X DELETE http://127.0.0.1:8000/models/lgbm_demo
```

## Where artifacts are stored

`models/<name>/` contains `meta.json` (parameters, features, metrics, learning curve, importance, test sample),
`stats.joblib` (training-period statistics) and the model: `model.joblib` (Random Forest, LightGBM — includes the preprocessing)
or `model.keras` + `mlp_state.joblib` (MLP, with preprocessing and both scalers).

## Results (test period from 2015-04-01, open days)

| Model | Train time, s | WAPE | MAE | RMSE | R² |
|---|---|---|---|---|---|
| Random Forest | 2.60 | 0.1115 | 800.27 | 1096.92 | 0.8502 |
| LightGBM | 1.21 | 0.1099 | 788.91 | 1060.76 | 0.8599 |
| Keras MLP (run 1) | 25.86 | 0.1081 | 776.18 | 1055.04 | 0.8614 |
| Keras MLP (run 2) | 122.18 | 0.1079 | 774.87 | 1041.83 | 0.8649 |
| Baseline (store × weekday mean) | – | 0.2936 | 2108.21 | 2859.46 | −0.0181 |

All three models cut the baseline error by about 63%. LightGBM gives the best quality/speed trade-off.
The full write-up with screenshots is in [`../reports/project-2-report.pdf`](../reports/project-2-report.pdf).
