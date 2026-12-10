"""Corpus loading (BBC News Summary folders or CSV), labelling and document-level splitting."""
from __future__ import annotations

import hashlib
import io
import logging
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import Settings
from .errors import DatasetUnavailable
from .labeling import label_sentences
from .sample_data import generate_records
from .text import extract_title, split_sentences, split_sentences_with_paragraphs

log = logging.getLogger("bbc.data")
SPLITS = ("train", "val", "test")


@dataclass
class Document:
    doc_id: str
    category: str
    title: str | None
    sentences: list[str]
    para_ids: list[int]
    summary: str
    summary_sentences: list[str]
    labels: list[int] = field(default_factory=list)
    split: str = ""

    @property
    def text(self) -> str:
        return " ".join(self.sentences)


@dataclass
class Corpus:
    docs: list[Document]
    source: str            # "bbc-folders" | "bbc-csv" | "synthetic-demo"
    path: str
    n_raw: int
    n_dropped: int
    categories: list[str]
    fingerprint: str

    def split_docs(self, split: str) -> list[Document]:
        return [d for d in self.docs if d.split == split]

    def by_id(self, doc_id: str) -> Document | None:
        return next((d for d in self.docs if d.doc_id == doc_id), None)


# ------------------------------------------------------------------ reading
def _read_text(p: Path) -> str:
    raw = p.read_bytes()
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def _find_folders(root: Path, depth: int = 4):
    names_a, names_s = {"news articles", "news_articles", "articles"}, {"summaries", "summary"}
    candidates = [root] + [p for p in root.rglob("*") if p.is_dir() and len(p.relative_to(root).parts) <= depth]
    for d in candidates:
        subs = {c.name.lower(): c for c in d.iterdir() if c.is_dir()} if d.exists() else {}
        a = next((subs[n] for n in subs if n in names_a), None)
        s = next((subs[n] for n in subs if n in names_s), None)
        if a and s:
            return a, s
    return None


def _records_from_folders(arts: Path, sums: Path) -> list[dict]:
    recs = []
    for cat_dir in sorted(p for p in arts.iterdir() if p.is_dir()):
        sdir = sums / cat_dir.name
        if not sdir.exists():
            continue
        for f in sorted(cat_dir.glob("*.txt")):
            sf = sdir / f.name
            if sf.exists():
                recs.append(dict(category=cat_dir.name.lower(), name=f.stem, title=None,
                                 text=_read_text(f), summary=_read_text(sf)))
    return recs


_COLS = dict(
    text=["text", "article", "articles", "content", "body", "news_article", "news articles"],
    summary=["summary", "summaries", "highlights", "reference", "ref_summary"],
    category=["category", "label", "topic", "class"],
    title=["title", "headline"],
)


# Class sizes of the original BBC News Summary corpus (2225 articles). Some CSV exports drop the category
# column but keep the original order (business, entertainment, politics, sport, tech); it is restored from that.
_BBC_CLASS_SIZES = (("business", 510), ("entertainment", 386), ("politics", 417), ("sport", 511), ("tech", 401))
_GLUED = re.compile(r"([a-z0-9)%\"\u201d][.!?][\"'\u201d\u2019]?)(?=[\"\u201cA-Z])")


def repair_glued(text: str) -> str:
    """Some exports join summary sentences without a space (``sales.The``); put the space back."""
    return _GLUED.sub(r"\1 ", text)


def _infer_categories(n: int) -> list[str] | None:
    if n != sum(k for _, k in _BBC_CLASS_SIZES):
        return None
    return [c for c, k in _BBC_CLASS_SIZES for _ in range(k)]


def _records_from_csv(path: Path) -> list[dict]:
    df = None
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            df = pd.read_csv(path, encoding=enc)
            break
        except Exception:  # noqa: BLE001
            continue
    if df is None:
        return []
    low = {c.lower().strip(): c for c in df.columns}
    pick = {k: next((low[n] for n in v if n in low), None) for k, v in _COLS.items()}
    if not pick["text"] or not pick["summary"]:
        return []
    recs = []
    inferred = None if pick["category"] else _infer_categories(len(df))
    if not pick["category"]:
        log.warning("%s has no category column - %s", path.name,
                    "restored from the original BBC order" if inferred else "category set to 'unknown'")
    for i, row in df.iterrows():
        if pd.isna(row[pick["text"]]) or pd.isna(row[pick["summary"]]):
            continue
        if pick["category"] and not pd.isna(row[pick["category"]]):
            cat = str(row[pick["category"]]).lower()
        else:
            cat = inferred[i] if inferred else "unknown"
        title = str(row[pick["title"]]) if pick["title"] and not pd.isna(row[pick["title"]]) else None
        recs.append(dict(category=cat, name=f"{i + 1:04d}", title=title,
                         text=str(row[pick["text"]]), summary=str(row[pick["summary"]])))
    return recs


def _safe_extract(zf: zipfile.ZipFile, target: Path) -> None:
    target = target.resolve()
    for m in zf.namelist():
        if not (target / m).resolve().is_relative_to(target):
            raise ValueError(f"unsafe path in archive: {m}")
    zf.extractall(target)


def _download(url: str, target: Path) -> None:
    log.info("downloading dataset from %s", url)
    target.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:  # noqa: S310
        data = r.read()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        _safe_extract(zf, target)


def _discover(data_dir: Path):
    if not data_dir.exists():
        return None
    folders = _find_folders(data_dir)
    if folders:
        return "bbc-folders", folders
    for csv in sorted(data_dir.rglob("*.csv")):
        recs = _records_from_csv(csv)
        if recs:
            return "bbc-csv", (csv, recs)
    return None


# ------------------------------------------------------------------ building
def build_document(rec: dict, threshold: float) -> Document | None:
    title, body = (rec["title"], rec["text"]) if rec.get("title") else extract_title(rec["text"])
    if rec.get("title"):  # explicit title column: drop duplicated headline line if present
        t2, rest = extract_title(rec["text"])
        if t2 and t2.strip() == rec["title"].strip():
            body = rest
    pairs = split_sentences_with_paragraphs(body)
    ref = split_sentences(repair_glued(rec["summary"]))
    if len(pairs) < 3 or not ref:
        return None
    sents = [s for s, _ in pairs]
    labels = label_sentences(sents, ref, threshold)
    if sum(labels) == 0:
        return None
    return Document(doc_id=f"{rec['category']}-{rec['name']}", category=rec["category"], title=title,
                    sentences=sents, para_ids=[p for _, p in pairs], summary="\n".join(ref),
                    summary_sentences=ref, labels=labels)


def split_doc_ids(doc_ids: list[str], categories: list[str], val_size: float, test_size: float,
                  seed: int) -> dict[str, list[str]]:
    """Document-level, category-stratified split (stratification is dropped for tiny classes)."""
    ids = np.array(doc_ids)
    cats = np.array(categories)

    def _split(idx, size, strat):
        counts = pd.Series(strat).value_counts()
        stratify = strat if counts.min() >= 2 and int(size * len(idx)) >= len(counts) else None
        return train_test_split(idx, test_size=size, random_state=seed, stratify=stratify)

    idx = np.arange(len(ids))
    rest, test = _split(idx, test_size, cats)
    train, val = _split(rest, val_size / (1 - test_size), cats[rest])
    return {"train": ids[train].tolist(), "val": ids[val].tolist(), "test": ids[test].tolist()}


def assert_no_leakage(docs: list[Document]) -> None:
    seen: dict[str, str] = {}
    for d in docs:
        if d.doc_id in seen and seen[d.doc_id] != d.split:
            raise AssertionError(f"document {d.doc_id} appears in two splits")
        seen[d.doc_id] = d.split
    if len({d.doc_id for d in docs}) != len(docs):
        raise AssertionError("duplicate document ids")


def load_corpus(settings: Settings) -> Corpus:
    found = _discover(settings.data_dir)
    if not found and settings.dataset_url:
        try:
            _download(settings.dataset_url, settings.data_dir)
            found = _discover(settings.data_dir)
        except Exception as exc:  # noqa: BLE001
            log.error("dataset download failed: %s", exc)
    if found:
        source, payload = found
        if source == "bbc-folders":
            recs, path = _records_from_folders(*payload), str(payload[0].parent)
        else:
            path, recs = str(payload[0]), payload[1]
    elif settings.allow_sample:
        log.warning("BBC data not found in %s - using SYNTHETIC demo corpus", settings.data_dir)
        source, path, recs = "synthetic-demo", "built-in", generate_records()
    else:
        raise DatasetUnavailable(
            f"No BBC News Summary data found in {settings.data_dir} and BBC_ALLOW_SAMPLE is disabled.")
    if not recs:
        raise DatasetUnavailable(f"Dataset in {settings.data_dir} contained no readable article/summary pairs.")

    seen, uniq = set(), []
    for r in recs:  # the corpus contains verbatim duplicate articles; keep one copy so splits cannot leak
        key = " ".join(r["text"].split())
        if key not in seen:
            seen.add(key)
            uniq.append(r)
    if len(uniq) < len(recs):
        log.info("removed %d duplicate articles", len(recs) - len(uniq))
    recs = uniq

    if settings.max_docs:
        per = -(-settings.max_docs // len({r['category'] for r in recs}))
        counts: dict[str, int] = {}
        capped = []
        for r in recs:
            counts[r["category"]] = counts.get(r["category"], 0) + 1
            if counts[r["category"]] <= per:
                capped.append(r)
        recs = capped

    docs = [d for d in (build_document(r, settings.label_threshold) for r in recs) if d]
    if len(docs) < 20:
        raise DatasetUnavailable(f"Only {len(docs)} usable documents found - need at least 20.")
    parts = split_doc_ids([d.doc_id for d in docs], [d.category for d in docs],
                          settings.val_size, settings.test_size, settings.split_seed)
    lookup = {i: s for s, ids in parts.items() for i in ids}
    for d in docs:
        d.split = lookup[d.doc_id]
    assert_no_leakage(docs)
    fp = hashlib.sha1(
        (",".join(sorted(f"{d.doc_id}:{d.split}" for d in docs)) + f"|{settings.label_threshold}").encode()
    ).hexdigest()[:12]
    log.info("corpus ready: source=%s docs=%d dropped=%d", source, len(docs), len(recs) - len(docs))
    return Corpus(docs=docs, source=source, path=path, n_raw=len(recs), n_dropped=len(recs) - len(docs),
                  categories=sorted({d.category for d in docs}), fingerprint=fp)
