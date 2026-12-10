"""Target construction: which source sentences belong to the human summary?

Strategy ("one-to-one ROUGE-1 alignment")
-----------------------------------------
Reference summaries in BBC News Summary are written by humans and are only
*mostly* extractive: sentences are copied verbatim or lightly edited. So an exact
string match would lose positives, while a loose "any overlap" rule would label
far too many sentences. We therefore:

1. Compute the ROUGE-1 F1 (unigram overlap) between every reference sentence and
   every source sentence.
2. Greedily take pairs in descending score, enforcing a ONE-TO-ONE matching
   (a source sentence is used once and a reference sentence is used once), and
   accept a pair only if F1 >= ``threshold`` (default 0.5).
3. Source sentences that were matched get ``is_summary = 1``; all others 0.

Properties: the number of positives never exceeds the number of reference
sentences (top-K oracle with K = reference length), paraphrased sentences are
still found, and one long source sentence cannot absorb several short reference
sentences. Documents that end up with no positive sentence are unusable for
supervised learning and are dropped when the corpus is built.
"""
from __future__ import annotations

from collections import Counter

import numpy as np

from .text import tokenize


def rouge1_f1(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    overlap = sum((a & b).values())
    if overlap == 0:
        return 0.0
    p, r = overlap / sum(b.values()), overlap / sum(a.values())
    return 2 * p * r / (p + r)


def label_sentences(source: list[str], reference: list[str], threshold: float = 0.5) -> list[int]:
    src = [Counter(tokenize(s)) for s in source]
    ref = [Counter(tokenize(s)) for s in reference]
    pairs = []
    for i, r in enumerate(ref):
        for j, s in enumerate(src):
            f = rouge1_f1(r, s)
            if f >= threshold:
                pairs.append((f, i, j))
    pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_ref, used_src = set(), set()
    labels = np.zeros(len(source), dtype=int)
    for _, i, j in pairs:
        if i in used_ref or j in used_src:
            continue
        used_ref.add(i)
        used_src.add(j)
        labels[j] = 1
    return labels.tolist()
