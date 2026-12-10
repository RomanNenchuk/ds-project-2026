"""Aggregations behind the EDA endpoints."""
from __future__ import annotations

import numpy as np

from .features import ALL_FEATURES
from .service import DatasetService


def wc(s: str) -> int:
    return len(s.split())


def eda_payload(ds: DatasetService, categories: list[str] | None) -> dict:
    corpus = ds.corpus
    cats = [c for c in (categories or corpus.categories) if c in corpus.categories]
    docs = [d for d in corpus.docs if d.category in cats]
    records = []
    for d in docs:
        aw, sw = wc(d.text), wc(d.summary)
        records.append(dict(doc_id=d.doc_id, category=d.category, split=d.split, n_sentences=len(d.sentences),
                            article_words=aw, summary_words=sw, summary_sentences=len(d.summary_sentences),
                            compression=sw / max(aw, 1), n_positive=int(sum(d.labels))))
    train = [d for d in docs if d.split == "train"]
    pos_abs = {}
    rel_bins = [[0, 0] for _ in range(10)]
    for d in train:
        n = len(d.sentences)
        for i, l in enumerate(d.labels):
            if i < 25:
                a = pos_abs.setdefault(i, [0, 0])
                a[0] += l
                a[1] += 1
            b = min(int(i / n * 10), 9)
            rel_bins[b][0] += l
            rel_bins[b][1] += 1
    n_sent = sum(len(d.sentences) for d in docs)
    n_pos = sum(sum(d.labels) for d in docs)
    return dict(
        categories=cats,
        documents=records,
        stats=dict(n_docs=len(docs), n_sentences=n_sent, n_positive=int(n_pos),
                   positive_rate=n_pos / max(n_sent, 1),
                   mean_article_words=float(np.mean([r["article_words"] for r in records])) if records else 0,
                   mean_summary_words=float(np.mean([r["summary_words"] for r in records])) if records else 0,
                   mean_compression=float(np.mean([r["compression"] for r in records])) if records else 0),
        lead_bias=dict(
            split="train",
            absolute=[dict(position=i, rate=v[0] / v[1], n=v[1]) for i, v in sorted(pos_abs.items())],
            relative=[dict(decile=i, rate=v[0] / max(v[1], 1), n=v[1]) for i, v in enumerate(rel_bins)]),
        keywords={c: v for c, v in ds.keywords().items() if c in cats})


def feature_distributions(ds: DatasetService, features: list[str], categories: list[str] | None,
                          max_rows: int, seed: int = 0) -> dict:
    td = ds.training_data()
    feats = [f for f in features if f in ALL_FEATURES] or ["pos_rel"]
    cats = np.array([d.category for d in td.docs["train"] for _ in d.sentences])
    mask = np.isin(cats, categories) if categories else np.ones(len(cats), bool)
    idx = np.flatnonzero(mask)
    if len(idx) > max_rows:
        idx = np.random.default_rng(seed).choice(idx, max_rows, replace=False)
    X = td.tables["train"].X
    return dict(split="train", features=feats, n_rows=int(len(idx)),
                label=td.y["train"][idx].tolist(),
                values={f: X[f].values[idx].astype(float).round(5).tolist() for f in feats})
