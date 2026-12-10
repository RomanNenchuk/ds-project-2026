"""Build rossm_train_df.csv / rossm_test_df.csv from the raw Kaggle Rossmann files.

Usage (from this folder):
    python prepare_data.py --kaggle-dir /path/to/rossmann-store-sales --out-dir ./data

Needs Kaggle's train.csv and store.csv. It keeps 100 stores that have a complete daily record
(2013-01-01 .. 2015-07-31), so train = 100 x 730 days = 73,000 rows and test = 100 x 212 = 21,200 rows.
If you already have the course CSVs you do not need this script.

Note: the store selection here (seeded random sample of complete stores) may differ from the one
used for the course files; the pipeline does not depend on which 100 stores are used.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kaggle-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--n-stores", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    train = pd.read_csv(args.kaggle_dir / "train.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
    store = pd.read_csv(args.kaggle_dir / "store.csv")
    df = train.merge(store[["Store", "StoreType", "Assortment", "CompetitionDistance"]], on="Store", how="left")
    df["StateHoliday"] = df["StateHoliday"].astype(str)

    n_days = df["Date"].nunique()
    complete = df.groupby("Store")["Date"].nunique()
    complete = complete[complete == n_days].index.to_numpy()
    if len(complete) < args.n_stores:
        raise SystemExit(f"Only {len(complete)} stores have a complete record; need {args.n_stores}.")
    chosen = np.sort(np.random.default_rng(args.seed).choice(complete, args.n_stores, replace=False))
    df = df[df["Store"].isin(chosen)].copy()
    df["CompetitionDistance"] = df["CompetitionDistance"].fillna(df["CompetitionDistance"].median())

    df["year"] = df["Date"].dt.year
    df["month"] = df["Date"].dt.month
    df["monthday"] = df["Date"].dt.day
    df["weekday"] = df["Date"].dt.dayofweek
    df["logSales"] = np.log1p(df["Sales"])
    df["monthSales"] = df.groupby(["Store", "year", "month"])["Sales"].transform("mean")
    df["logMonthSales"] = np.log1p(df["monthSales"])  # informational only; the service recomputes it from training data
    df = df.drop(columns=["DayOfWeek"]).sort_values(["Store", "Date"])

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_df = df[df["Date"] < "2015-01-01"]
    test_df = df[df["Date"] >= "2015-01-01"]
    train_df.to_csv(args.out_dir / "rossm_train_df.csv", index=False)
    test_df.to_csv(args.out_dir / "rossm_test_df.csv", index=False)
    print(f"train: {len(train_df):,} rows, test: {len(test_df):,} rows -> {args.out_dir.resolve()}")


if __name__ == "__main__":
    main()
