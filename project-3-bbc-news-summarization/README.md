# BBC News Summary - extractive summarization demo

Extractive summarization framed as **sentence ranking**: a classical ML model predicts
`P(is_summary = 1 | sentence, document)`, the top-N sentences are picked with **FAISS-based
anti-duplication**, and the result is evaluated with **ROUGE** against Lead-N and TextRank baselines.

```
┌──────────────┐  REST/JSON   ┌───────────────────────┐
│ Streamlit UI │ ───────────▶ │ FastAPI ML service    │──▶ models volume (/models)
│  :8501       │              │  :8000                │──▶ ./data (BBC News Summary)
└──────────────┘              └───────────────────────┘
   Jupyter notebook ───────────────▲  (REST only)
```

## Quick start

```bash
docker compose up --build        # UI: http://localhost:8501   API docs: http://localhost:8000/docs
```

* **Real data:** download *BBC News Summary* (e.g. from Kaggle) and unpack it into `./data` so that
  `data/.../News Articles/<category>/*.txt` and `data/.../Summaries/<category>/*.txt` exist
  (a single CSV with article / summary / category columns also works). Alternatively set
  `BBC_DATASET_URL` to a zip URL (see `.env.example`). Then click **Reload dataset** in the sidebar or
  `docker compose restart api`.
* **No data?** The API falls back to a small **synthetic demo corpus** (flagged with a banner in the UI) so the
  whole stack runs out of the box. Numbers on it are not BBC results. Set `BBC_ALLOW_SAMPLE=false` to disable.
* Optional Jupyter service: `docker compose --profile notebook up` -> http://localhost:8888 (token `bbc`),
  open `rest_client_demo.ipynb`. Or run it locally with `pip install jupyter requests pandas`.
* Training is synchronous and only runs when you press **Train model** (or call the API). The first training
  builds and caches the feature table (seconds on a 2,000-article corpus, a bit longer with the real BBC vocabulary).

## Streamlit pages

| Page | What it does |
|---|---|
| Data Exploration | corpus stats, category filter, length/compression distributions, lead bias, feature distributions by class, class-TF-IDF keywords per category |
| Model Training | choose model, feature groups and hyperparameters; metrics vs baselines, ROC/PR, confusion matrix, importances, LightGBM learning curves; inspect any saved model |
| Model Comparison | leaderboard (models + Lead-N + TextRank), grouped bar charts, side-by-side summaries on test articles |
| Interactive Summarization | paste text / upload `.txt` / pick a held-out article; set N and FAISS threshold; highlighted source with per-sentence scores; live ROUGE when a reference exists |

## Design decisions

**Target labeling (`is_summary`).** Reference summaries are human-written and lightly edited, so exact matching
loses positives. For every document we compute ROUGE-1 F1 between each reference sentence and each source
sentence, then take pairs greedily by score under a **one-to-one matching** and accept those with F1 >= 0.5
(`LABEL_THRESHOLD`). Hence #positives <= #reference sentences (a top-K oracle with K = reference length), paraphrases are
still found, and one long sentence cannot absorb several reference sentences. Articles with no aligned sentence are dropped.

**Leakage prevention.**
* Split at **document level**, stratified by category, fixed seed (70/15/15). The split is global, so every saved
  model shares the same held-out test articles and models are directly comparable.
* TF-IDF (document-level IDF), TruncatedSVD and StandardScaler are **fit on the train split only**.
* The F1 decision threshold is tuned on **validation**, never on test; LightGBM early stopping uses validation.

**Features (39, in 7 selectable groups).**
position (absolute/relative index, first sentence, paragraph start, document length) - length (tokens, chars, ratio to document mean) -
similarity (TF-IDF cosine to headline / first sentence / document centroid, max similarity to any other sentence) -
graph (**TextRank** centrality, its rank, degree) - lexical cues (number density, capitalised-entity density as a lightweight NER proxy, quote flag, cue phrases such as *said / announced / according to*) -
TF-IDF salience (mean/max weight, coverage of the document's top-10 keywords) - semantic (16 SVD components).

**Models.** `RandomForest`, `LightGBM` (early stopping + learning curves, via `lgb.train`) and `LogisticRegression`
behind one interface: `fit`, `predict_proba`, `get_feature_importance`, `save`, `load`.

**Inference with FAISS.** Sentences are embedded with TruncatedSVD (64 dims) of their TF-IDF vector and L2-normalised;
candidates are visited by descending score and skipped when `IndexFlatIP` finds an already selected sentence with
cosine > threshold (default 0.70; 1.0 disables). Selected sentences are returned in original order.

**Evaluation.** Sentence level: ROC-AUC, PR-AUC, F1. Document level: ROUGE-1/2/L F1 (stemmed `rouge-score`) with N = reference
summary length, against **Lead-N** and unsupervised **TextRank**, also shown for the model without dedup.

**Architecture.** The UI and notebook import no ML code; the UI ships only `client/api_client.py` (requests + per-endpoint timeouts).
The model volume is mounted into the API container only (a small deviation from "shared volume": sharing files with
the UI would bypass the REST boundary). One uvicorn worker keeps models and cached features in memory;
concurrent training is rejected with 409.

## Project layout

```
backend/app/{config,main,logging_config}.py   settings, app factory, JSON logging + request IDs
backend/app/api/                              routes, Pydantic v2 schemas, DI
backend/app/core/                             text, data, labeling, features, models, dedup (FAISS),
                                              evaluation, training, summarizer, store, service, eda
backend/tests/                                pytest (split integrity, labels, features, FAISS, models, API errors, loaders)
frontend/{app.py,views/,ui/,client/}          Streamlit app, theme, REST client; frontend/.streamlit/config.toml = light theme
notebooks/rest_client_demo.ipynb              REST-only notebook client
```

## API cheat sheet (`http://localhost:8000/docs` for full OpenAPI)

```bash
curl localhost:8000/health
curl localhost:8000/dataset/info
curl localhost:8000/features

# train (synchronous)
curl -X POST localhost:8000/models/train -H 'content-type: application/json' -d '{
  "name":"lgbm_v1","model_type":"lightgbm","feature_groups":["position","similarity","graph","lexical","tfidf"],
  "hyperparams":{"n_estimators":500,"learning_rate":0.05,"early_stopping_rounds":30},"eval_sim_threshold":0.7}'

curl localhost:8000/models                       # list      | GET /models/{name} details+report
curl -X DELETE localhost:8000/models/lgbm_v1     # 204

# summarize one / many
curl -X POST localhost:8000/summarize -H 'content-type: application/json' -d '{
  "model_name":"lgbm_v1","text":"Headline\n\nFirst sentence. Second sentence. Third one.","n_sentences":2,"sim_threshold":0.7}'
curl -X POST localhost:8000/summarize/batch -H 'content-type: application/json' -d '{
  "model_name":"lgbm_v1","n_sentences":2,"items":[{"text":"A. B. C."},{"text":"D. E. F."}]}'

# evaluation
curl -X POST localhost:8000/evaluate -H 'content-type: application/json' -d '{"model_name":"lgbm_v1","split":"test"}'
curl localhost:8000/baselines
curl -X POST localhost:8000/compare -H 'content-type: application/json' -d '{"model_names":["lgbm_v1"],"doc_ids":["business-002"]}'
curl 'localhost:8000/dataset/documents?split=test&limit=5'
```

Errors are JSON `{"detail": ..., "code": ...}`: **404** unknown model/document, **409** name exists / training in progress /
dataset unavailable, **422** invalid input (bad hyperparameters, empty text, unknown feature group).

## Tests

```bash
cd backend  && pip install -r requirements-dev.txt && pytest      # 40 tests, ~10 s
cd frontend && pip install -r requirements-dev.txt && pytest      # REST client behaviour
```

## Configuration (environment variables of the `api` service)

`BBC_DATA_DIR`, `MODELS_DIR`, `BBC_DATASET_URL`, `BBC_ALLOW_SAMPLE`, `BBC_MAX_DOCS`, `LABEL_THRESHOLD`, `SPLIT_SEED`, `N_JOBS`, `LOG_LEVEL`.
The UI uses `API_URL` (default `http://api:8000`).
