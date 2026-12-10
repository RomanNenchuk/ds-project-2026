"""Sentence-level classification metrics and document-level ROUGE evaluation."""
from __future__ import annotations

import math
from typing import Callable, Sequence

import numpy as np
from rouge_score import rouge_scorer
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score, precision_recall_curve,
                             roc_auc_score, roc_curve)

from .dedup import select_top_n

_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def to_builtin(o):
    """Recursively convert numpy types and NaN/inf to JSON-safe python values."""
    if isinstance(o, dict):
        return {str(k): to_builtin(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_builtin(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_builtin(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return None if (math.isnan(o) or math.isinf(o)) else float(o)
    return o


def best_f1_threshold(y: np.ndarray, s: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    p, r, t = precision_recall_curve(y, s)
    f = 2 * p[:-1] * r[:-1] / np.maximum(p[:-1] + r[:-1], 1e-12)
    return float(t[int(np.argmax(f))]) if len(t) else 0.5


def classification_metrics(y: np.ndarray, s: np.ndarray, threshold: float) -> dict:
    pred = (s >= threshold).astype(int)
    two = len(np.unique(y)) > 1
    return dict(
        roc_auc=roc_auc_score(y, s) if two else float("nan"),
        pr_auc=average_precision_score(y, s) if two else float("nan"),
        f1=f1_score(y, pred, zero_division=0),
        threshold=threshold, positive_rate=float(np.mean(y)), n=int(len(y)))


def _down(a: np.ndarray, m: int = 200) -> list[float]:
    if len(a) <= m:
        return a.tolist()
    return a[np.linspace(0, len(a) - 1, m).astype(int)].tolist()


def curves(y: np.ndarray, s: np.ndarray) -> dict:
    if len(np.unique(y)) < 2:
        return dict(roc=dict(fpr=[], tpr=[]), pr=dict(precision=[], recall=[]))
    fpr, tpr, _ = roc_curve(y, s)
    p, r, _ = precision_recall_curve(y, s)
    return dict(roc=dict(fpr=_down(fpr), tpr=_down(tpr)), pr=dict(precision=_down(p), recall=_down(r)))


def confusion(y: np.ndarray, s: np.ndarray, threshold: float) -> list[list[int]]:
    return confusion_matrix(y, (s >= threshold).astype(int), labels=[0, 1]).tolist()


def rouge(reference: str, candidate: str) -> dict[str, float]:
    sc = _SCORER.score(reference, candidate)
    return {k: float(v.fmeasure) for k, v in sc.items()}


def reference_length(doc) -> int:
    return max(1, min(len(doc.summary_sentences), len(doc.sentences)))


def evaluate_system(docs: Sequence, table, scores: np.ndarray, sim_threshold: float | None,
                    n_sentences: int | None = None, per_doc: bool = False) -> dict:
    """Mean ROUGE F1 of top-N summaries. N defaults to the reference summary length."""
    agg = {"rouge1": [], "rouge2": [], "rougeL": []}
    rows = []
    for k, d in enumerate(docs):
        sl = table.doc_slice(k)
        n = n_sentences or reference_length(d)
        sel = select_top_n(scores[sl], table.emb[sl], n, sim_threshold).selected
        r = rouge(d.summary, " ".join(d.sentences[i] for i in sel))
        for m in agg:
            agg[m].append(r[m])
        if per_doc:
            rows.append(dict(doc_id=d.doc_id, selected=sel, **r))
    out = {m: float(np.mean(v)) if v else float("nan") for m, v in agg.items()}
    out["n_docs"] = len(docs)
    if per_doc:
        out["per_doc"] = rows
    return out


def baseline_scores(table) -> dict[str, np.ndarray]:
    """Score vectors behind the two baselines: Lead-N and unsupervised TextRank."""
    return {"lead_n": 1.0 / (1.0 + table.X["pos_abs"].values), "textrank": table.X["textrank"].values}
