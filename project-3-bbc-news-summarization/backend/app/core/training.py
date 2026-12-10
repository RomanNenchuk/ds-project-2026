"""End-to-end training of one named model + evaluation report."""
from __future__ import annotations

import logging
import time
from datetime import datetime, timezone

import numpy as np

from ..config import Settings
from .evaluation import (baseline_scores, best_f1_threshold, classification_metrics, confusion, curves,
                         evaluate_system, to_builtin)
from .features import resolve_feature_names
from .models import create_model
from .service import DatasetService
from .store import ModelStore

log = logging.getLogger("bbc.training")


def train_and_save(ds: DatasetService, store: ModelStore, settings: Settings, *, name: str, model_type: str,
                   feature_groups: list[str], hyperparams: dict, eval_sim_threshold: float,
                   overwrite: bool) -> dict:
    if store.exists(name) and not overwrite:
        from .errors import ConflictError
        raise ConflictError(f"model '{name}' already exists (use overwrite=true)")
    t0 = time.time()
    td = ds.training_data()
    feats = resolve_feature_names(feature_groups)
    Xtr = td.scaled["train"][feats].values.astype(np.float32)
    Xva = td.scaled["val"][feats].values.astype(np.float32)
    Xte = td.scaled["test"][feats].values.astype(np.float32)
    ytr, yva, yte = td.y["train"], td.y["val"], td.y["test"]

    model = create_model(model_type, hyperparams, feats, settings.split_seed, settings.n_jobs)
    log.info("training %s (%s) on %d sentences, %d features", name, model_type, len(ytr), len(feats))
    model.fit(Xtr, ytr, Xva, yva)
    s_va, s_te = model.predict_proba(Xva), model.predict_proba(Xte)
    thr = best_f1_threshold(yva, s_va)            # threshold tuned on VALIDATION only

    cls = {"val": classification_metrics(yva, s_va, thr), "test": classification_metrics(yte, s_te, thr)}
    base_cls, base_scores = {}, {}
    for bname in ("lead_n", "textrank"):
        sv = baseline_scores(td.tables["val"])[bname]
        st = baseline_scores(td.tables["test"])[bname]
        bt = best_f1_threshold(yva, sv)
        base_cls[bname] = {"val": classification_metrics(yva, sv, bt), "test": classification_metrics(yte, st, bt)}
        base_scores[bname] = st

    test_docs, test_tab = td.docs["test"], td.tables["test"]
    systems = {
        "model": evaluate_system(test_docs, test_tab, s_te, eval_sim_threshold),
        "model_no_dedup": evaluate_system(test_docs, test_tab, s_te, None),
        "lead_n": evaluate_system(test_docs, test_tab, base_scores["lead_n"], None),
        "textrank": evaluate_system(test_docs, test_tab, base_scores["textrank"], None),
    }
    report = to_builtin(dict(
        classification=dict(**cls, baselines=base_cls),
        summarization=dict(split="test", n_docs=len(test_docs), n_mode="reference_length",
                           sim_threshold=eval_sim_threshold, systems=systems),
        curves=curves(yte, s_te), confusion_matrix=confusion(yte, s_te, thr),
        feature_importance=model.get_feature_importance(), learning_curves=model.learning_curves,
        best_iteration=model.best_iteration))
    seconds = round(time.time() - t0, 2)
    c = ds.corpus
    meta = to_builtin(dict(
        name=name, model_type=model_type, hyperparams=model.params, feature_groups=feature_groups,
        feature_names=feats, threshold=thr, eval_sim_threshold=eval_sim_threshold,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"), train_seconds=seconds,
        dataset=dict(source=c.source, fingerprint=c.fingerprint, label_threshold=settings.label_threshold,
                     n_train_docs=len(td.docs["train"]), n_val_docs=len(td.docs["val"]),
                     n_test_docs=len(test_docs)),
        metrics=dict(
            roc_auc=cls["test"]["roc_auc"], pr_auc=cls["test"]["pr_auc"], f1=cls["test"]["f1"],
            rouge1=systems["model"]["rouge1"], rouge2=systems["model"]["rouge2"], rougeL=systems["model"]["rougeL"]),
        baselines={k: {m: systems[k][m] for m in ("rouge1", "rouge2", "rougeL")} for k in ("lead_n", "textrank")}))
    store.save(name, meta, model, td.pipeline, report, overwrite=overwrite)
    log.info("saved model %s in %.1fs (test ROUGE-1 %.3f)", name, seconds, systems["model"]["rouge1"])
    return dict(meta=meta, report=report)
