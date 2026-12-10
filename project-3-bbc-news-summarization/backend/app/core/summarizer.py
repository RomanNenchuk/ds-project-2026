"""Inference: score sentences, select top-N with FAISS anti-duplication, restore order."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dedup import select_top_n
from .errors import InvalidInput
from .data import Document
from .evaluation import rouge
from .store import ModelBundle
from .text import extract_title, split_sentences_with_paragraphs

MAX_SENTENCES = 1500


def build_input_document(text: str, title: str | None = None, detect_title: bool = True) -> tuple[Document, bool]:
    detected = False
    body = text
    if not title and detect_title:
        title, body = extract_title(text)
        detected = title is not None
    pairs = split_sentences_with_paragraphs(body)
    if not pairs:
        raise InvalidInput("text contains no sentences")
    if len(pairs) > MAX_SENTENCES:
        raise InvalidInput(f"text has {len(pairs)} sentences; the limit is {MAX_SENTENCES}")
    doc = Document(doc_id="adhoc", category="", title=title, sentences=[s for s, _ in pairs],
                   para_ids=[p for _, p in pairs], summary="", summary_sentences=[])
    return doc, detected


@dataclass
class SummaryResult:
    title: str | None
    title_detected: bool
    sentences: list[dict]
    selected: list[int]
    summary: str
    n_requested: int
    rouge: dict | None
    note: str | None


def summarize(bundle: ModelBundle, text: str, n: int, sim_threshold: float, title: str | None = None,
              detect_title: bool = True, reference: str | None = None) -> SummaryResult:
    doc, detected = build_input_document(text, title, detect_title)
    table = bundle.pipeline.transform([doc])
    scores = bundle.score_table(table)
    sel = select_top_n(scores, table.emb, n, sim_threshold)
    rank = np.argsort(np.argsort(-scores))
    rows = []
    for i, s in enumerate(doc.sentences):
        dup = sel.skipped.get(i)
        rows.append(dict(index=i, text=s, score=float(scores[i]), rank=int(rank[i]) + 1, selected=i in sel.selected,
                         duplicate_of=dup[0] if dup else None, similarity=dup[1] if dup else None))
    summary = " ".join(doc.sentences[i] for i in sel.selected)
    want = min(n, len(doc.sentences))
    note = (f"Only {len(sel.selected)} of {want} requested sentences were selected: the rest were too similar to "
            "already selected ones. Raise the similarity threshold to allow more.") if len(sel.selected) < want else None
    return SummaryResult(title=doc.title, title_detected=detected, sentences=rows, selected=sel.selected,
                         summary=summary, n_requested=n, rouge=rouge(reference, summary) if reference else None,
                         note=note)
