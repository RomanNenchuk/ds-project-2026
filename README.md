# Data Science Projects 2026

[![tests](https://github.com/RomanNenchuk/ds-project-2026/actions/workflows/tests.yml/badge.svg)](https://github.com/RomanNenchuk/ds-project-2026/actions/workflows/tests.yml)

Three proof-of-concept machine-learning systems built for the *Data Science project* course
(Ivan Franko National University of Lviv, Department of System Design, 2026).
Author: Roman Nenchuk, group FeI-42.

Every project follows the same end-to-end shape: **data → EDA → feature pipeline → training and validation →
REST microservice (FastAPI) → web UI (Streamlit) → Docker Compose**, with an automated test suite.

| # | Project | ML task | Data | Models | Key result |
|---|---|---|---|---|---|
| 1 | [Real estate price prediction](project-1-real-estate-price-prediction/) | Regression | Synthetic generator, 20,000 properties × 40 features, 20 US cities | Random Forest, XGBoost, LightGBM | XGBoost: R² 0.961, MAPE 8.9% (holdout) |
| 2 | [Rossmann sales forecasting](project-2-rossmann-sales-forecasting/) | Time-series regression | Rossmann Store Sales (Kaggle), 100 stores, 2013–2015 | Random Forest, LightGBM, Keras MLP | Test WAPE 0.108 vs 0.294 baseline (−63%) |
| 3 | [BBC news summarization](project-3-bbc-news-summarization/) | Extractive summarization (sentence classification + ranking) | BBC News Summary, 2,225 articles / 39,879 sentences | Logistic Regression, Random Forest, LightGBM + FAISS dedup | ROC-AUC 0.874, ROUGE-1 0.817 vs 0.630 Lead-N |

## Repository layout

```
ds-project-2026/
├── project-1-real-estate-price-prediction/   FastAPI + Streamlit, ml_core package, 16 tests
├── project-2-rossmann-sales-forecasting/     FastAPI + Streamlit, Keras/LightGBM/RF, 34 tests
├── project-3-bbc-news-summarization/         backend/ (FastAPI) + frontend/ (Streamlit), 45 tests
├── reports/                                  PDF report for each project + control-questions report
└── .github/workflows/tests.yml               CI: runs all three test suites on every push
```

## Quick start

Each project starts with one command from its folder:

```bash
cd project-1-real-estate-price-prediction    # or project-2-..., project-3-...
docker compose up --build
# UI:      http://localhost:8501
# API docs http://localhost:8000/docs
```

Project 1 generates its own data. Projects 2 and 3 expect the public datasets in their `data/` folder
(see each project's README for the exact files).

Local run without Docker and the test commands are described in each project's README.

## Reports

| Report | File |
|---|---|
| Project 1 — real estate price prediction | [reports/project-1-report.pdf](reports/project-1-report.pdf) |
| Project 2 — Rossmann sales forecasting | [reports/project-2-report.pdf](reports/project-2-report.pdf) |
| Project 3 — BBC news summarization | [reports/project-3-report.pdf](reports/project-3-report.pdf) |
| Answers to the course control questions (in Ukrainian) | [reports/answers.txt](reports/answers.txt) · [DOCX](reports/control-questions-report.docx) |

## Data and models in git

Datasets and trained model artifacts are intentionally **not** committed: Project 1 regenerates its data
deterministically (`seed=42`), Projects 2–3 mount public datasets via Docker volumes, and models are
re-created by the training endpoint. This keeps the repository small (no Git LFS needed).
