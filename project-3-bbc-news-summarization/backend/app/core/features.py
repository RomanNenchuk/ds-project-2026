"""Feature engineering: sentence-in-document features for importance prediction.

Everything that is *fitted* (TF-IDF vocabulary/IDF, SVD, scaler) is fitted on the
TRAIN split only (``FeaturePipeline.fit``) and merely applied elsewhere.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler, normalize

N_SVD_FEATURES = 16
EMB_DIM = 64

FEATURE_GROUPS: dict[str, dict] = {
    "position": dict(label="Position", description="Absolute/relative sentence position, first sentence, paragraph start, document length.",
                     features=["pos_abs", "pos_rel", "is_first", "is_para_start", "doc_n_sents"]),
    "length": dict(label="Length", description="Token/char counts and length relative to the document mean.",
                   features=["len_tokens", "len_chars", "len_ratio"]),
    "similarity": dict(label="Similarity", description="TF-IDF cosine to the headline, first sentence and document centroid; redundancy.",
                       features=["sim_title", "sim_first", "sim_centroid", "max_sim_other"]),
    "graph": dict(label="Graph (TextRank)", description="TextRank centrality in the sentence-similarity graph, its rank and degree.",
                  features=["textrank", "textrank_rank", "degree"]),
    "lexical": dict(label="Lexical cues", description="Number density, capitalised-entity density, quotes, cue phrases (said, announced, ...).",
                    features=["num_density", "has_number", "ner_density", "quote_flag", "cue_count"]),
    "tfidf": dict(label="TF-IDF salience", description="Mean/max TF-IDF weight and coverage of the document's top keywords.",
                  features=["tfidf_mean", "tfidf_max", "kw_coverage"]),
    "svd": dict(label="Semantic (SVD)", description=f"First {N_SVD_FEATURES} TruncatedSVD components of the TF-IDF sentence vector.",
                features=[f"svd_{i}" for i in range(N_SVD_FEATURES)]),
}
ALL_FEATURES = [f for g in FEATURE_GROUPS.values() for f in g["features"]]
CUES = ["said", "says", "according to", "announced", "reported", "plans to", "expected to", "will ", "would ",
        "however", "as a result", "therefore", "overall", "in addition", "key", "major", "record", "biggest"]
_CUE_RE = re.compile("|".join(re.escape(c) for c in CUES))
_STRIP = "\"'“”‘’()[],.;:!?"


def resolve_feature_names(groups: Sequence[str]) -> list[str]:
    unknown = [g for g in groups if g not in FEATURE_GROUPS]
    if unknown:
        raise ValueError(f"unknown feature groups: {unknown}")
    wanted = {f for g in groups for f in FEATURE_GROUPS[g]["features"]}
    return [f for f in ALL_FEATURES if f in wanted]


class DocLike(Protocol):
    title: str | None
    sentences: list[str]
    para_ids: list[int]


@dataclass
class FeatureTable:
    X: pd.DataFrame          # raw (unscaled) features, columns = ALL_FEATURES
    emb: np.ndarray          # L2-normalised sentence embeddings (n_rows, d) for FAISS
    offsets: np.ndarray      # row boundaries per document
    doc_ids: list[str]

    def doc_slice(self, k: int) -> slice:
        return slice(int(self.offsets[k]), int(self.offsets[k + 1]))


def textrank(sim: np.ndarray, d: float = 0.85, iters: int = 100, tol: float = 1e-6) -> np.ndarray:
    """PageRank over a sentence-similarity matrix; scores are scaled to mean 1."""
    n = len(sim)
    if n == 1:
        return np.ones(1)
    W = sim.copy()
    np.fill_diagonal(W, 0.0)
    rs = W.sum(1)
    P = np.divide(W, rs[:, None], out=np.full_like(W, 1.0 / n), where=(rs > 0)[:, None])
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        nr = (1 - d) / n + d * (P.T @ r)
        done = np.abs(nr - r).sum() < tol
        r = nr
        if done:
            break
    return r * n / r.sum()


def _lexical(sentence: str) -> tuple[int, int, int, int, int, int]:
    toks = sentence.split()
    digits = sum(any(c.isdigit() for c in t) for t in toks)
    ents = 0
    for i, t in enumerate(toks):
        t = t.strip(_STRIP)
        if i > 0 and len(t) >= 2 and t[0].isupper():
            ents += 1
    quote = int('"' in sentence or "“" in sentence)
    cues = len(_CUE_RE.findall(sentence.lower() + " "))
    return len(toks), len(sentence), digits, ents, quote, min(cues, 5)


class FeaturePipeline:
    def __init__(self, seed: int = 42, max_features: int = 30000, min_df: int = 2):
        self.seed, self.max_features, self.min_df = seed, max_features, min_df
        self.tfidf: TfidfVectorizer | None = None
        self.svd: TruncatedSVD | None = None
        self.scaler: StandardScaler | None = None

    # ---- fit (TRAIN ONLY) -------------------------------------------------
    def fit(self, docs: Sequence[DocLike]) -> "FeaturePipeline":
        self.fit_transform(docs)
        return self

    def fit_transform(self, docs: Sequence[DocLike]) -> FeatureTable:
        texts = [((d.title + ". ") if d.title else "") + " ".join(d.sentences) for d in docs]
        self.tfidf = TfidfVectorizer(stop_words="english", sublinear_tf=True, norm=None, ngram_range=(1, 2),
                                     min_df=self.min_df, max_features=self.max_features,
                                     token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
        self.tfidf.fit(texts)
        sents = [s for d in docs for s in d.sentences]
        Sn = normalize(self.tfidf.transform(sents))
        k = max(2, min(EMB_DIM, Sn.shape[1] - 1, Sn.shape[0] - 1))
        self.svd = TruncatedSVD(n_components=k, n_iter=5, random_state=self.seed).fit(Sn)
        table = self.transform(docs)
        self.scaler = StandardScaler().fit(table.X.values)
        return table

    # ---- transform --------------------------------------------------------
    def scale(self, X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(self.scaler.transform(X[ALL_FEATURES].values), columns=ALL_FEATURES, index=X.index)

    def transform(self, docs: Sequence[DocLike], doc_ids: list[str] | None = None) -> FeatureTable:
        sizes = [len(d.sentences) for d in docs]
        offsets = np.concatenate([[0], np.cumsum(sizes)]).astype(int)
        total = int(offsets[-1])
        sents = [s for d in docs for s in d.sentences]
        raw = self.tfidf.transform(sents).tocsr()
        titles = [d.title if d.title else (d.sentences[0] if d.sentences else "") for d in docs]
        Tn = normalize(self.tfidf.transform(titles)).tocsr()
        Sn = normalize(raw).tocsr()
        emb = self.svd.transform(Sn)
        emb = normalize(emb).astype(np.float32)

        F = {name: np.zeros(total, dtype=np.float32) for name in ALL_FEATURES}
        for k, d in enumerate(docs):
            a, b = offsets[k], offsets[k + 1]
            n = b - a
            if n == 0:
                continue
            S, R = Sn[a:b], raw[a:b]
            sim = (S @ S.T).toarray()
            off = sim.copy()
            np.fill_diagonal(off, 0.0)
            lex = np.array([_lexical(s) for s in d.sentences], dtype=float)
            ntok = np.maximum(lex[:, 0], 1)
            idx = np.arange(n)
            pids = np.asarray(d.para_ids)
            centroid = np.asarray(S.mean(axis=0)).ravel()
            cn = np.linalg.norm(centroid)
            tr = textrank(sim)
            nnz = np.maximum(np.diff(R.indptr), 1)
            colsum = np.asarray(R.sum(axis=0)).ravel()
            topk = np.argpartition(-colsum, min(10, len(colsum) - 1))[:10] if colsum.any() else np.array([], int)
            cover = (R[:, topk] > 0).sum(1).A1 / max(len(topk), 1) if len(topk) else np.zeros(n)

            F["pos_abs"][a:b] = idx
            F["pos_rel"][a:b] = idx / max(n - 1, 1)
            F["is_first"][a:b] = (idx == 0)
            F["is_para_start"][a:b] = np.r_[1, (pids[1:] != pids[:-1])]
            F["doc_n_sents"][a:b] = n
            F["len_tokens"][a:b] = lex[:, 0]
            F["len_chars"][a:b] = lex[:, 1]
            F["len_ratio"][a:b] = lex[:, 0] / max(lex[:, 0].mean(), 1e-9)
            F["sim_title"][a:b] = (S @ Tn[k].T).toarray().ravel()
            F["sim_first"][a:b] = sim[:, 0]
            F["sim_centroid"][a:b] = (S @ centroid).ravel() / cn if cn > 0 else 0.0
            F["max_sim_other"][a:b] = off.max(1) if n > 1 else 0.0
            F["textrank"][a:b] = tr
            F["textrank_rank"][a:b] = np.argsort(np.argsort(-tr)) / max(n - 1, 1)
            F["degree"][a:b] = off.sum(1) / max(n - 1, 1)
            F["num_density"][a:b] = lex[:, 2] / ntok
            F["has_number"][a:b] = lex[:, 2] > 0
            F["ner_density"][a:b] = lex[:, 3] / ntok
            F["quote_flag"][a:b] = lex[:, 4]
            F["cue_count"][a:b] = lex[:, 5]
            F["tfidf_mean"][a:b] = np.asarray(R.sum(axis=1)).ravel() / nnz
            F["tfidf_max"][a:b] = R.max(axis=1).toarray().ravel()
            F["kw_coverage"][a:b] = cover
        for i in range(N_SVD_FEATURES):
            if i < emb.shape[1]:
                F[f"svd_{i}"] = emb[:, i].copy()
        X = pd.DataFrame(F, columns=ALL_FEATURES)
        ids = doc_ids or [getattr(d, "doc_id", str(i)) for i, d in enumerate(docs)]
        return FeatureTable(X=X, emb=emb, offsets=offsets, doc_ids=ids)
