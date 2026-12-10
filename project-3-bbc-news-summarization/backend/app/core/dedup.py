"""Greedy top-N selection with FAISS-based semantic anti-duplication."""
from __future__ import annotations

from dataclasses import dataclass, field

import faiss
import numpy as np


@dataclass
class Selection:
    selected: list[int]                                       # chronological order
    skipped: dict[int, tuple[int, float]] = field(default_factory=dict)  # idx -> (similar_to, cosine)


def select_top_n(scores: np.ndarray, emb: np.ndarray | None, n: int,
                 sim_threshold: float | None = 0.70) -> Selection:
    """Pick the n highest-scoring sentences, skipping any whose cosine similarity to an
    already selected sentence exceeds ``sim_threshold``; return them in document order.

    ``emb`` must be L2-normalised so inner product == cosine. ``sim_threshold`` of None
    or >= 1 disables the filter.
    """
    scores = np.asarray(scores, dtype=float)
    n = int(max(1, min(n, len(scores))))
    order = np.argsort(-scores, kind="stable")
    use_dedup = emb is not None and sim_threshold is not None and sim_threshold < 1.0
    selected: list[int] = []
    skipped: dict[int, tuple[int, float]] = {}
    index = faiss.IndexFlatIP(emb.shape[1]) if use_dedup else None
    for i in order:
        if len(selected) >= n:
            break
        if use_dedup:
            v = np.ascontiguousarray(emb[i:i + 1], dtype=np.float32)
            if index.ntotal:
                sims, ids = index.search(v, 1)
                if sims[0, 0] > sim_threshold:
                    skipped[int(i)] = (selected[int(ids[0, 0])], float(sims[0, 0]))
                    continue
            index.add(v)
        selected.append(int(i))
    return Selection(selected=sorted(selected), skipped=skipped)
