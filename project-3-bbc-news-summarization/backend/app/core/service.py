"""Dataset service: lazily loads the corpus and builds (cached) train/val/test feature tables."""
from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from ..config import Settings
from .data import Corpus, Document, load_corpus
from .evaluation import baseline_scores, evaluate_system
from .features import FeaturePipeline, FeatureTable


@dataclass
class TrainingData:
    pipeline: FeaturePipeline
    docs: dict[str, list[Document]]
    tables: dict[str, FeatureTable]
    scaled: dict[str, pd.DataFrame]
    y: dict[str, np.ndarray]


class DatasetService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._lock = threading.RLock()
        self._corpus: Corpus | None = None
        self._td: TrainingData | None = None
        self._kw: dict | None = None
        self._baselines: dict = {}

    @property
    def is_loaded(self) -> bool:
        return self._corpus is not None

    @property
    def corpus(self) -> Corpus:
        with self._lock:
            if self._corpus is None:
                self._corpus = load_corpus(self.settings)
            return self._corpus

    def reload(self) -> Corpus:
        with self._lock:
            self._corpus = self._td = self._kw = None
            self._baselines = {}
            return self.corpus

    def training_data(self) -> TrainingData:
        with self._lock:
            if self._td is None:
                c = self.corpus
                docs = {s: c.split_docs(s) for s in ("train", "val", "test")}
                pipe = FeaturePipeline(seed=self.settings.split_seed)
                tables = {"train": pipe.fit_transform(docs["train"])}          # fit on TRAIN only
                tables["val"] = pipe.transform(docs["val"])
                tables["test"] = pipe.transform(docs["test"])
                tables["train"].doc_ids = [d.doc_id for d in docs["train"]]
                for s in ("val", "test"):
                    tables[s].doc_ids = [d.doc_id for d in docs[s]]
                scaled = {s: pipe.scale(t.X) for s, t in tables.items()}
                y = {s: np.array([l for d in docs[s] for l in d.labels]) for s in docs}
                self._td = TrainingData(pipe, docs, tables, scaled, y)
            return self._td

    def keywords(self, top: int = 15) -> dict[str, list[dict]]:
        """Class-based TF-IDF: each category's TRAIN text is one pseudo-document."""
        with self._lock:
            if self._kw is None:
                train = self.corpus.split_docs("train")
                cats = self.corpus.categories
                texts = [" ".join(d.text for d in train if d.category == c) for c in cats]
                vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, token_pattern=r"(?u)\b[^\W\d_]{3,}\b")
                M = vec.fit_transform(texts)
                terms = np.array(vec.get_feature_names_out())
                self._kw = {}
                for i, c in enumerate(cats):
                    row = M[i].toarray().ravel()
                    top_i = np.argsort(-row)[:top]
                    self._kw[c] = [dict(term=str(terms[j]), score=float(row[j])) for j in top_i]
            return self._kw

    def baselines(self, split: str = "test") -> dict:
        with self._lock:
            if split not in self._baselines:
                td = self.training_data()
                sc = baseline_scores(td.tables[split])
                self._baselines[split] = {
                    name: evaluate_system(td.docs[split], td.tables[split], s, None) for name, s in sc.items()}
            return self._baselines[split]
