# Data folder

Place the **BBC News Summary** dataset here (mounted into the API container at `/data`), e.g. the Kaggle archive layout:

```
data/BBC News Summary/News Articles/<category>/001.txt
data/BBC News Summary/Summaries/<category>/001.txt
```

A single CSV also works, e.g. `data/bbc_news_data.csv` with `Text` and `Summary` columns (an extra index column is ignored; column names are case-insensitive). If the CSV has no category column and exactly 2225 rows, categories are restored from the original BBC order (business 510, entertainment 386, politics 417, sport 511, tech 401); otherwise they become `unknown`. Verbatim duplicate articles are dropped and glued summary sentences (`sales.The`) are repaired on load. Without data the API falls back to a small synthetic demo corpus.
After adding files, click **Reload dataset** in the UI or run `docker compose restart api`.

Tip: set `BBC_ALLOW_SAMPLE=false` in `.env` so a missing dataset is an error instead of a silent switch to synthetic data. Models trained earlier on other data stay in the `models` volume; retrain them (tick *Overwrite*) after changing the dataset.
