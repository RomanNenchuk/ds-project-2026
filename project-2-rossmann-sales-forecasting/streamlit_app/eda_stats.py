"""Pure pandas helpers for the EDA page (no Streamlit / Plotly imports, so they are easy to test)."""
from __future__ import annotations

import numpy as np
import pandas as pd

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]


def promo_uplift_by_store(work: pd.DataFrame) -> pd.Series:
    """Relative sales lift on promo days per store, controlling for the weekday.

    For every (store, weekday) the mean sales with Promo=1 are divided by the mean with Promo=0;
    the ratios are averaged per store. Stores/weekdays without both kinds of days are skipped.
    """
    g = work.groupby(["Store", "weekday", "Promo"])["Sales"].mean().unstack("Promo")
    if 0 not in g.columns or 1 not in g.columns:
        return pd.Series(dtype=float, name="promo_uplift")
    ratio = (g[1] / g[0].replace(0, np.nan)) - 1
    return ratio.groupby("Store").mean().rename("promo_uplift")


def store_table(work: pd.DataFrame) -> pd.DataFrame:
    """One row per store: totals, daily mean, volatility, promo lift and static attributes."""
    g = work.groupby("Store")["Sales"]
    table = pd.DataFrame({
        "total_sales": g.sum(),
        "mean_daily": g.mean(),
        "cv": g.std() / g.mean(),          # coefficient of variation = how bumpy the store's sales are
        "open_days": g.size(),
    })
    attrs = work.groupby("Store")[["StoreType", "Assortment", "CompetitionDistance"]].first()
    table = table.join(attrs).join(promo_uplift_by_store(work))
    if "Customers" in work.columns:
        sums = work.groupby("Store")[["Sales", "Customers"]].sum()
        table["sales_per_customer"] = sums["Sales"] / sums["Customers"].replace(0, np.nan)
    return table.reset_index()


def weekday_month_heatmap(work: pd.DataFrame) -> pd.DataFrame:
    """Mean sales, weekdays (rows) x months (columns)."""
    pivot = work.pivot_table(index="weekday", columns="month", values="Sales", aggfunc="mean")
    pivot = pivot.reindex(index=range(7), columns=range(1, 13))
    pivot.index = WEEKDAYS
    pivot.columns = MONTHS
    return pivot


def store_month_index(work: pd.DataFrame, top_n: int = 25) -> pd.DataFrame:
    """Store x calendar month, each store indexed to its own average (100 = typical month).

    Shows seasonality and dips per store independent of store size. Rows are the top_n stores by total sales.
    """
    top = work.groupby("Store")["Sales"].sum().nlargest(top_n).index
    sub = work[work["Store"].isin(top)].copy()
    sub["ym"] = sub["Date"].dt.to_period("M").astype(str)
    pivot = sub.pivot_table(index="Store", columns="ym", values="Sales", aggfunc="mean")
    index = pivot.div(pivot.mean(axis=1), axis=0) * 100
    return index.loc[top.intersection(index.index)] if len(index) else index


def holiday_effect(work: pd.DataFrame, column: str) -> pd.DataFrame:
    """Mean sales per value of a holiday column and % difference from the baseline value ('0')."""
    g = work.groupby(column)["Sales"].agg(["mean", "size"]).reset_index()
    g[column] = g[column].astype(str)
    base_rows = g[g[column] == "0"]
    if len(base_rows):
        base = float(base_rows["mean"].iloc[0])
        g["vs_baseline_pct"] = (g["mean"] / base - 1) * 100
    else:
        g["vs_baseline_pct"] = np.nan
    return g.rename(columns={"mean": "mean_sales", "size": "days"})


def linear_fit(x: pd.Series, y: pd.Series) -> tuple[float, float, float]:
    """Least-squares line y = a*x + b and the R² of that line."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 3 or np.ptp(x[ok]) == 0:
        return float("nan"), float("nan"), float("nan")
    a, b = np.polyfit(x[ok], y[ok], 1)
    r2 = float(np.corrcoef(x[ok], y[ok])[0, 1] ** 2)
    return float(a), float(b), r2


def insights(work: pd.DataFrame, all_rows: pd.DataFrame) -> list[str]:
    """Plain-language findings for the current filters (markdown strings)."""
    out: list[str] = []
    if work.empty:
        return out

    wd = work.groupby("weekday")["Sales"].mean()
    best, worst = int(wd.idxmax()), int(wd.idxmin())
    out.append(f"**{WEEKDAYS[best]}** is the strongest weekday (≈{wd[best]:,.0f} per store-day); "
               f"**{WEEKDAYS[worst]}** is the weakest (≈{wd[worst]:,.0f}).")

    uplift = promo_uplift_by_store(work).dropna()
    if len(uplift):
        out.append(f"A promotion lifts a store's sales by a median of **{uplift.median() * 100:+.0f}%** "
                   f"(same store, same weekday); the effect ranges from {uplift.quantile(0.1) * 100:+.0f}% "
                   f"to {uplift.quantile(0.9) * 100:+.0f}% across stores (10th–90th percentile).")

    month = work.groupby("month")["Sales"].mean()
    if len(month) > 1:
        m_hi, m_lo = int(month.idxmax()), int(month.idxmin())
        out.append(f"Seasonality: **{MONTHS[m_hi - 1]}** has the highest average daily sales "
                   f"({month[m_hi]:,.0f}), **{MONTHS[m_lo - 1]}** the lowest ({month[m_lo]:,.0f}).")

    closed = 1 - float(all_rows["Open"].mean())
    out.append(f"**{closed * 100:.1f}%** of store-days are closed (zero sales) — the service always forecasts 0 for them.")

    totals = work.groupby("Store")["Sales"].sum().sort_values(ascending=False)
    if len(totals) >= 10:
        k = max(1, round(len(totals) * 0.1))
        out.append(f"The top {k} store(s) ({k / len(totals) * 100:.0f}% of the selection) generate "
                   f"**{totals.head(k).sum() / totals.sum() * 100:.0f}%** of total sales.")

    if "Customers" in work.columns:
        _, _, r2 = linear_fit(work["Customers"], work["Sales"])
        if np.isfinite(r2):
            out.append(f"Customers explain about **{r2 * 100:.0f}%** of the variation in daily sales — "
                       "but they are unknown in advance, so they are excluded from the model (leakage).")
    return out
