import pandas as pd

from app.config import Settings
from app.core.data import load_corpus


def test_bbc_folder_layout_with_cp1252_files(tmp_path, records):
    base = tmp_path / "BBC News Summary"
    for r in records:
        for sub, content in (("News Articles", r["title"] + "\n\n" + r["text"]), ("Summaries", r["summary"])):
            p = base / sub / r["category"]
            p.mkdir(parents=True, exist_ok=True)
            (p / f"{r['name']}.txt").write_bytes(content.replace("'", "\x92").encode("cp1252", errors="ignore"))
    c = load_corpus(Settings(data_dir=tmp_path, models_dir=tmp_path / "m"))
    assert c.source == "bbc-folders" and len(c.docs) == len(records)
    assert c.docs[0].title and all(sum(d.labels) >= 1 for d in c.docs)


def test_csv_layout(tmp_path, records):
    pd.DataFrame([dict(Articles=r["title"] + "\n\n" + r["text"], Summaries=r["summary"], Category=r["category"])
                  for r in records]).to_csv(tmp_path / "bbc.csv", index=False)
    c = load_corpus(Settings(data_dir=tmp_path, models_dir=tmp_path / "m"))
    assert c.source == "bbc-csv" and len(c.docs) == len(records)


def test_max_docs_caps_corpus(tmp_path):
    c = load_corpus(Settings(data_dir=tmp_path / "none", models_dir=tmp_path / "m", max_docs=50))
    assert len(c.docs) <= 50
