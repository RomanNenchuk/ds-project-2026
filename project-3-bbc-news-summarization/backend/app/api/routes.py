"""REST endpoints."""
from __future__ import annotations

import logging
import time
from typing import Optional

import numpy as np
from fastapi import APIRouter, Depends, Query, Response

from ..core import eda as eda_mod
from ..core.errors import ConflictError, InvalidInput, NotFoundError
from ..core.evaluation import baseline_scores, evaluate_system, rouge, to_builtin
from ..core.features import ALL_FEATURES, FEATURE_GROUPS
from ..core.summarizer import summarize
from ..core.training import train_and_save
from ..core.dedup import select_top_n
from .deps import AppState, get_state
from .schemas import (BatchSummarizeRequest, BatchSummarizeResponse, CompareRequest, EvaluateRequest,
                      SummarizeRequest, SummarizeResponse, TrainRequest)

log = logging.getLogger("bbc.api")
router = APIRouter()
START = time.time()
Err = {404: {"description": "Not found"}, 409: {"description": "Conflict"}, 422: {"description": "Validation error"}}


# ----------------------------------------------------------------- system
@router.get("/health", tags=["system"])
def health(st: AppState = Depends(get_state)):
    return dict(status="ok", version=st.settings.version, uptime_s=round(time.time() - START, 1),
                dataset_loaded=st.dataset.is_loaded, n_models=len(st.store.list_meta()))


@router.get("/features", tags=["system"], summary="Feature groups and feature names")
def features():
    return dict(groups=FEATURE_GROUPS, all_features=ALL_FEATURES)


# ----------------------------------------------------------------- dataset
@router.get("/dataset/info", tags=["dataset"], responses=Err)
def dataset_info(st: AppState = Depends(get_state)):
    c = st.dataset.corpus
    counts = {}
    for d in c.docs:
        counts.setdefault(d.category, {"train": 0, "val": 0, "test": 0})[d.split] += 1
    s = st.settings
    return dict(source=c.source, path=c.path, is_demo_data=c.source == "synthetic-demo", n_documents=len(c.docs),
                n_dropped=c.n_dropped, categories=c.categories, split_counts=counts, fingerprint=c.fingerprint,
                split=dict(seed=s.split_seed, val_size=s.val_size, test_size=s.test_size, level="document",
                           stratified_by="category"),
                labeling=dict(strategy="one-to-one ROUGE-1 F1 alignment of reference sentences to source sentences",
                              threshold=s.label_threshold),
                defaults=dict(sim_threshold=s.default_sim_threshold))


@router.post("/dataset/reload", tags=["dataset"], responses=Err)
def dataset_reload(st: AppState = Depends(get_state)):
    if st.train_lock.locked():
        raise ConflictError("training is in progress")
    st.dataset.reload()
    return dataset_info(st)


@router.get("/dataset/eda", tags=["dataset"], responses=Err)
def dataset_eda(categories: Optional[str] = Query(None, description="comma-separated"),
                st: AppState = Depends(get_state)):
    cats = [c for c in categories.split(",") if c] if categories else None
    return to_builtin(eda_mod.eda_payload(st.dataset, cats))


@router.get("/dataset/feature-distributions", tags=["dataset"], responses=Err)
def feature_distributions(features: str = Query(..., description="comma-separated feature names"),
                          categories: Optional[str] = None, max_rows: int = Query(4000, ge=100, le=20000),
                          st: AppState = Depends(get_state)):
    names = [f for f in features.split(",") if f]
    bad = [f for f in names if f not in ALL_FEATURES]
    if bad:
        raise InvalidInput(f"unknown features: {bad}")
    cats = [c for c in categories.split(",") if c] if categories else None
    return to_builtin(eda_mod.feature_distributions(st.dataset, names, cats, max_rows))


@router.get("/dataset/documents", tags=["dataset"], responses=Err)
def list_documents(split: Optional[str] = Query(None, pattern="^(train|val|test)$"), category: Optional[str] = None,
                   limit: int = Query(50, ge=1, le=500), offset: int = Query(0, ge=0),
                   st: AppState = Depends(get_state)):
    docs = [d for d in st.dataset.corpus.docs
            if (not split or d.split == split) and (not category or d.category == category)]
    return dict(total=len(docs), items=[dict(doc_id=d.doc_id, category=d.category, split=d.split,
                                             title=d.title or d.sentences[0][:80], n_sentences=len(d.sentences))
                                        for d in docs[offset:offset + limit]])


@router.get("/dataset/documents/{doc_id}", tags=["dataset"], responses=Err)
def get_document(doc_id: str, st: AppState = Depends(get_state)):
    d = st.dataset.corpus.by_id(doc_id)
    if d is None:
        raise NotFoundError(f"document '{doc_id}' not found")
    body = "\n\n".join(" ".join(d.sentences[i] for i, p in enumerate(d.para_ids) if p == pid)
                       for pid in sorted(set(d.para_ids)))
    return dict(doc_id=d.doc_id, category=d.category, split=d.split, title=d.title, text=body,
                reference_summary=d.summary, labels=d.labels, n_sentences=len(d.sentences),
                reference_length=len(d.summary_sentences))


# ----------------------------------------------------------------- models
@router.get("/models", tags=["models"])
def list_models(st: AppState = Depends(get_state)):
    return dict(items=st.store.list_meta())


@router.get("/models/{name}", tags=["models"], responses=Err)
def get_model(name: str, st: AppState = Depends(get_state)):
    return dict(meta=st.store.get_meta(name), report=st.store.get_report(name))


@router.delete("/models/{name}", tags=["models"], status_code=204, responses=Err)
def delete_model(name: str, st: AppState = Depends(get_state)):
    st.store.delete(name)
    return Response(status_code=204)


@router.post("/models/train", tags=["models"], responses=Err,
             summary="Train and persist a model (synchronous, can take up to a few minutes)")
def train(req: TrainRequest, st: AppState = Depends(get_state)):
    if st.store.exists(req.name) and not req.overwrite:
        raise ConflictError(f"model '{req.name}' already exists (use overwrite=true)")
    if not st.train_lock.acquire(blocking=False):
        raise ConflictError("another training run is in progress")
    try:
        st.dataset.corpus  # raises DatasetUnavailable (409) when there is no data
        return train_and_save(st.dataset, st.store, st.settings, name=req.name, model_type=req.model_type,
                              feature_groups=req.feature_groups, hyperparams=req.hyperparams,
                              eval_sim_threshold=req.eval_sim_threshold, overwrite=req.overwrite)
    except ValueError as exc:
        raise InvalidInput(str(exc)) from exc
    finally:
        st.train_lock.release()


@router.get("/baselines", tags=["models"], responses=Err, summary="ROUGE of Lead-N and TextRank baselines")
def baselines(split: str = Query("test", pattern="^(val|test)$"), st: AppState = Depends(get_state)):
    return dict(split=split, n_mode="reference_length", systems=to_builtin(st.dataset.baselines(split)))


# ----------------------------------------------------------------- summarisation
def _run(st: AppState, model_name: str, text: str, n: int, thr: float, title, detect, ref) -> SummarizeResponse:
    bundle = st.store.load(model_name)
    r = summarize(bundle, text, n, thr, title, detect, ref)
    return SummarizeResponse(model_name=model_name, title=r.title, title_detected=r.title_detected,
                             n_requested=n, n_selected=len(r.selected), summary=r.summary,
                             selected_indices=r.selected, sentences=r.sentences, rouge=r.rouge, note=r.note)


@router.post("/summarize", tags=["summarize"], response_model=SummarizeResponse, responses=Err)
def summarize_one(req: SummarizeRequest, st: AppState = Depends(get_state)):
    return _run(st, req.model_name, req.text, req.n_sentences, req.sim_threshold, req.title, req.detect_title,
                req.reference_summary)


@router.post("/summarize/batch", tags=["summarize"], response_model=BatchSummarizeResponse, responses=Err)
def summarize_batch(req: BatchSummarizeRequest, st: AppState = Depends(get_state)):
    st.store.get_meta(req.model_name)  # 404 early
    return BatchSummarizeResponse(model_name=req.model_name, results=[
        _run(st, req.model_name, it.text, req.n_sentences, req.sim_threshold, it.title, req.detect_title,
             it.reference_summary) for it in req.items])


# ----------------------------------------------------------------- evaluation
@router.post("/evaluate", tags=["evaluation"], responses=Err,
             summary="ROUGE on a held-out split for a saved model (+ baselines)")
def evaluate(req: EvaluateRequest, st: AppState = Depends(get_state)):
    bundle = st.store.load(req.model_name)
    docs = st.dataset.corpus.split_docs(req.split)[: req.max_docs]
    if not docs:
        raise InvalidInput("selected split is empty")
    table = bundle.pipeline.transform(docs)
    scores = bundle.score_table(table)
    systems = {"model": evaluate_system(docs, table, scores, req.sim_threshold, req.n_sentences),
               "model_no_dedup": evaluate_system(docs, table, scores, None, req.n_sentences)}
    if req.include_baselines:
        for k, s in baseline_scores(table).items():
            systems[k] = evaluate_system(docs, table, s, None, req.n_sentences)
    same = bundle.meta["dataset"]["fingerprint"] == st.dataset.corpus.fingerprint
    return to_builtin(dict(model_name=req.model_name, split=req.split, n_docs=len(docs),
                           n_mode="fixed" if req.n_sentences else "reference_length",
                           n_sentences=req.n_sentences, sim_threshold=req.sim_threshold, systems=systems,
                           dataset_matches_model=same,
                           warning=None if same else "dataset changed since this model was trained; "
                                                     "the split may overlap its training data"))


@router.post("/compare", tags=["evaluation"], responses=Err, summary="Side-by-side summaries of several systems")
def compare(req: CompareRequest, st: AppState = Depends(get_state)):
    corpus = st.dataset.corpus
    docs = []
    for i in req.doc_ids:
        d = corpus.by_id(i)
        if d is None:
            raise NotFoundError(f"document '{i}' not found")
        docs.append(d)
    bundles = {n: st.store.load(n) for n in req.model_names}
    td = st.dataset.training_data()
    out = []
    for d in docs:
        n = req.n_sentences or max(1, min(len(d.summary_sentences), len(d.sentences)))
        entry = dict(doc_id=d.doc_id, category=d.category, split=d.split, title=d.title, n_sentences=n,
                     reference=d.summary, systems={})

        def add(label, scores, emb, thr):
            sel = select_top_n(scores, emb, n, thr).selected
            text = " ".join(d.sentences[i] for i in sel)
            entry["systems"][label] = dict(summary=text, selected_indices=sel, rouge=rouge(d.summary, text))

        for name, b in bundles.items():
            t = b.pipeline.transform([d])
            add(name, b.score_table(t), t.emb, req.sim_threshold)
        if req.include_baselines:
            t = td.pipeline.transform([d])
            for k, s in baseline_scores(t).items():
                add(k, s, None, None)
        out.append(entry)
    return to_builtin(dict(items=out))
