"""Page 1: exploratory data analysis. Reads the CSVs directly (the only thing the UI does without the API)."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import settings
from charts import DIVERGING, PALETTE, RED, SEQUENTIAL, show
from eda_stats import (MONTHS, WEEKDAYS, holiday_effect, insights, linear_fit, store_month_index, store_table,
                       weekday_month_heatmap)


@st.cache_data(show_spinner="Loading CSV files…")
def load_data(data_dir: str) -> pd.DataFrame:
    frames = []
    for split in ("train", "test"):
        df = pd.read_csv(f"{data_dir}/rossm_{split}_df.csv", dtype={"StateHoliday": str}, parse_dates=["Date"])
        df["split"] = split
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["StateHoliday"] = df["StateHoliday"].astype(str)
    df["weekday"] = df["Date"].dt.dayofweek
    df["weekday_name"] = pd.Categorical(df["Date"].dt.day_name(), categories=WEEKDAYS, ordered=True)
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    if "logSales" not in df.columns:
        df["logSales"] = np.log1p(df["Sales"])
    return df


def _filters(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame] | None:
    """Returns (all rows after filters, rows used for charts, full unfiltered frame) or None."""
    with st.container(border=True):
        c1, c2, c3 = st.columns([2, 3, 1], vertical_alignment="bottom")
        dmin, dmax = df["Date"].min().date(), df["Date"].max().date()
        date_range = c1.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
        stores = c2.multiselect("Stores (empty = all)", sorted(df["Store"].unique()))
        open_only = c3.checkbox("Open days only", value=True, help="Closed days have Sales = 0 and distort averages.")
    if len(date_range) != 2:
        st.info("Pick both a start and an end date.")
        return None
    mask = (df["Date"].dt.date >= date_range[0]) & (df["Date"].dt.date <= date_range[1])
    if stores:
        mask &= df["Store"].isin(stores)
    data = df[mask]
    if data.empty:
        st.warning("No rows match the current filters.")
        return None
    work = data[data["Open"] == 1] if open_only else data
    if work.empty:
        st.warning("No open days in the current selection.")
        return None
    return data, work, df


# --------------------------------------------------------------------------- tabs
def _tab_overview(data: pd.DataFrame, work: pd.DataFrame) -> None:
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Total sales", f"{work['Sales'].sum() / 1e6:,.1f} M")
    k2.metric("Avg daily sales / store", f"{work['Sales'].mean():,.0f}")
    k3.metric("Stores", data["Store"].nunique())
    k4.metric("Days", data["Date"].nunique())
    k5.metric("Promo days", f"{data['Promo'].mean() * 100:.0f}%")

    st.subheader("Key findings")
    for line in insights(work, data):
        st.markdown(f"- {line}")

    c1, c2 = st.columns(2)
    with c1:
        show(px.histogram(work, x="Sales", nbins=60, title="Sales per store-day (heavily right-skewed)",
                          color_discrete_sequence=[RED]), height=320)
    with c2:
        show(px.histogram(work, x="logSales", nbins=60, title="logSales = log(1 + Sales) — close to symmetric",
                          color_discrete_sequence=[PALETTE[1]]), height=320)
    st.caption("The model predicts `logSales` because the log transform removes the skew; forecasts are converted back with expm1.")

    with st.expander("Raw data, column types and missing values"):
        info = pd.DataFrame({"dtype": data.dtypes.astype(str), "missing": data.isna().sum(),
                             "unique": data.nunique()})
        left, right = st.columns([1, 3])
        left.dataframe(info, use_container_width=True)
        right.dataframe(data.sample(min(15, len(data)), random_state=0), use_container_width=True)
        st.caption("`Customers` is only known after the day ends — fine for EDA, but never a model feature.")


def _tab_time(work: pd.DataFrame) -> None:
    c1, c2 = st.columns([1, 1])
    agg = c1.radio("Aggregation", ["Daily", "Weekly", "Monthly"], horizontal=True)
    freq = {"Daily": "D", "Weekly": "W", "Monthly": "M"}[agg]
    total = work.groupby(work["Date"].dt.to_period(freq))["Sales"].sum()
    total.index = total.index.to_timestamp()
    frame = total.rename("Sales").reset_index()
    fig = go.Figure(go.Scatter(x=frame["Date"], y=frame["Sales"], name=agg, mode="lines",
                               line={"color": "rgba(228,0,43,0.35)", "width": 1.5}))
    if agg != "Monthly" and len(frame) > 7:
        window = c2.slider("Smoothing window (periods)", 3, 60, 7 if agg == "Daily" else 4)
        fig.add_trace(go.Scatter(x=frame["Date"], y=frame["Sales"].rolling(window, center=True).mean(),
                                 name=f"{window}-period moving average", line={"color": RED, "width": 3}))
    fig.update_layout(title=f"{agg} total sales", yaxis_title="Sales")
    show(fig, height=380)

    left, right = st.columns(2)
    with left:
        hm = weekday_month_heatmap(work)
        show(px.imshow(hm, aspect="auto", color_continuous_scale=SEQUENTIAL,
                       title="Mean sales: weekday × month", labels={"color": "Sales"}), height=380)
    with right:
        monthly = work.groupby(["year", "month"])["Sales"].mean().reset_index()
        monthly["year"] = monthly["year"].astype(str)
        monthly["Month"] = monthly["month"].map(lambda m: MONTHS[m - 1])
        fig = px.line(monthly, x="Month", y="Sales", color="year", markers=True,
                      category_orders={"Month": MONTHS}, title="Seasonality: mean daily sales by month, per year")
        show(fig, height=380)
    st.caption("Darker cells = higher average daily sales. Sundays are mostly closed, so they only appear when open days are included "
               "or for the few stores that trade on Sundays.")


def _tab_stores(work: pd.DataFrame) -> None:
    table = store_table(work)
    table["label"] = "Store " + table["Store"].astype(str)

    st.subheader("Store map")
    st.caption("The dataset has no coordinates, so this is a *performance* map rather than a geographic one: "
               "every rectangle is a store, grouped by store type and assortment. Size = total sales, colour = average daily sales.")
    tree = px.treemap(table, path=[px.Constant("All stores"), "StoreType", "Assortment", "label"],
                      values="total_sales", color="mean_daily", color_continuous_scale=SEQUENTIAL,
                      hover_data={"mean_daily": ":,.0f", "total_sales": ":,.0f", "promo_uplift": ":.1%",
                                  "CompetitionDistance": ":,.0f"},
                      labels={"mean_daily": "avg daily sales"})
    tree.update_traces(root_color="rgba(0,0,0,0)")
    tree.update_layout(margin={"l": 0, "r": 0, "t": 10, "b": 0})
    show(tree, height=520)

    st.subheader("Store profiles")
    left, right = st.columns(2)
    with left:
        fig = px.scatter(table, x="CompetitionDistance", y="mean_daily", color="StoreType", size="total_sales",
                         hover_name="label", log_x=True, size_max=28, opacity=0.8,
                         labels={"mean_daily": "avg daily sales", "CompetitionDistance": "distance to nearest competitor (m, log)"},
                         title="Avg daily sales vs competition distance")
        show(fig, height=420)
    with right:
        fig = px.scatter(table.dropna(subset=["promo_uplift"]), x="mean_daily", y="promo_uplift", color="Assortment",
                         hover_name="label", opacity=0.8,
                         labels={"mean_daily": "avg daily sales", "promo_uplift": "promo uplift"},
                         title="Who benefits most from promotions?")
        fig.update_yaxes(tickformat=".0%")
        show(fig, height=420)
    st.caption("Bubble size = total sales. Small competitor distance does not automatically mean lower sales — "
               "store type and assortment usually matter more.")

    st.subheader("Rankings")
    n = st.slider("Stores shown", 5, min(40, max(5, len(table))), min(15, len(table)))
    a, b = st.columns(2)
    with a:
        top = table.nlargest(n, "total_sales").sort_values("total_sales")
        show(px.bar(top, x="total_sales", y="label", orientation="h", color="StoreType",
                    title=f"Top {n} stores by total sales"), height=max(320, 22 * n))
    with b:
        bumpy = table.nlargest(n, "cv").sort_values("cv")
        show(px.bar(bumpy, x="cv", y="label", orientation="h", color="StoreType",
                    labels={"cv": "coefficient of variation"}, title=f"Top {n} most volatile stores (harder to forecast)"),
             height=max(320, 22 * n))

    st.subheader("Store × month index")
    idx = store_month_index(work, top_n=min(25, len(table)))
    if len(idx):
        idx.index = "Store " + idx.index.astype(str)
        show(px.imshow(idx, aspect="auto", color_continuous_scale=DIVERGING, color_continuous_midpoint=100,
                       labels={"color": "index"}, title="Monthly sales index per store (100 = the store's own average month)"),
             height=max(360, 22 * len(idx)))
        st.caption("Red/blue show months above/below the store's own average. Vertical stripes are chain-wide effects "
                   "(seasonality, holidays); horizontal patterns are store-specific.")

    st.subheader("Compare stores")
    by_store = work.groupby("Store")["Sales"].sum().sort_values(ascending=False)
    chosen = st.multiselect("Stores for the daily time series", sorted(work["Store"].unique()),
                            default=list(by_store.index[:3]))
    if chosen:
        sel = work[work["Store"].isin(chosen)].assign(Store=lambda d: "Store " + d["Store"].astype(str))
        show(px.line(sel, x="Date", y="Sales", color="Store", title="Daily sales"), height=380)


def _tab_drivers(work: pd.DataFrame) -> None:
    st.subheader("Promotions")
    a, b = st.columns(2)
    with a:
        g = work.groupby(["weekday", "Promo"])["Sales"].mean().reset_index()
        g["Weekday"] = g["weekday"].map(lambda i: WEEKDAYS[i])
        g["Promo"] = g["Promo"].map({0: "no promo", 1: "promo"})
        show(px.bar(g, x="Weekday", y="Sales", color="Promo", barmode="group",
                    category_orders={"Weekday": WEEKDAYS}, color_discrete_map={"no promo": "#9CA3AF", "promo": RED},
                    title="Mean sales by weekday, with and without promo"), height=380)
    with b:
        table = store_table(work).dropna(subset=["promo_uplift"])
        if len(table):
            fig = px.histogram(table, x="promo_uplift", nbins=30, color_discrete_sequence=[RED],
                               title="Promo uplift per store (same weekday)")
            fig.add_vline(x=table["promo_uplift"].median(), line_dash="dash", line_color="#1F2937",
                          annotation_text=f"median {table['promo_uplift'].median() * 100:+.0f}%")
            fig.update_xaxes(tickformat=".0%")
            show(fig, height=380)
        else:
            st.info("Not enough promo / non-promo days to estimate uplift.")

    st.subheader("Holidays")
    cols = st.columns(2)
    for col, column, title in ((cols[0], "StateHoliday", "State holiday"), (cols[1], "SchoolHoliday", "School holiday")):
        eff = holiday_effect(work.assign(**{column: work[column].astype(str)}), column)
        with col:
            fig = px.bar(eff, x=column, y="vs_baseline_pct", text=eff["days"].map(lambda d: f"{d:,} days"),
                         labels={"vs_baseline_pct": "% vs normal days"}, title=f"{title}: effect on mean sales",
                         color_discrete_sequence=[PALETTE[1]])
            show(fig, height=340)
    st.caption("`0` = ordinary day. State holidays: a = public holiday, b = Easter, c = Christmas. Few days → noisy bars.")

    st.subheader("Store type × assortment")
    pivot = work.pivot_table(index="StoreType", columns="Assortment", values="Sales", aggfunc="mean")
    show(px.imshow(pivot, text_auto=",.0f", color_continuous_scale=SEQUENTIAL, aspect="auto",
                   title="Mean daily sales", labels={"color": "Sales"}), height=320)


def _tab_relationships(work: pd.DataFrame) -> None:
    sample = work.sample(min(6000, len(work)), random_state=0)
    a, b = st.columns(2)
    with a:
        fig = px.scatter(sample, x="Customers", y="Sales", color="StoreType", opacity=0.35, title="Sales vs customers")
        slope, intercept, r2 = linear_fit(work["Customers"], work["Sales"])
        if np.isfinite(slope):
            xs = np.array([work["Customers"].min(), work["Customers"].max()])
            fig.add_trace(go.Scatter(x=xs, y=slope * xs + intercept, mode="lines", name=f"fit (R² = {r2:.2f})",
                                     line={"color": "#111827", "dash": "dash"}))
        show(fig, height=400)
    with b:
        spc = work.assign(spc=work["Sales"] / work["Customers"].replace(0, np.nan)).dropna(subset=["spc"])
        show(px.box(spc, x="StoreType", y="spc", color="StoreType", labels={"spc": "sales per customer"},
                    title="Average basket (sales per customer) by store type"), height=400)
    st.caption(f"Scatter plots show a random sample of up to 6,000 rows (the fit uses all {len(work):,}).")

    numeric = work.assign(Promo=work["Promo"].astype(float))[
        [c for c in ("Sales", "Customers", "Promo", "SchoolHoliday", "CompetitionDistance", "weekday", "month")
         if c in work.columns]]
    corr = numeric.corr()
    show(px.imshow(corr, text_auto=".2f", zmin=-1, zmax=1, color_continuous_scale=DIVERGING, aspect="auto",
                   title="Correlation matrix"), height=460)


def render(client) -> None:
    st.title("Data exploration")
    try:
        df = load_data(str(settings.DATA_DIR))
    except FileNotFoundError as exc:
        st.error(f"Data file not found: {exc.filename}. Set DATA_DIR in .env (see .env.example).")
        return
    except Exception as exc:  # readable message instead of a traceback
        st.error(f"Could not read the data: {exc}")
        return

    result = _filters(df)
    if result is None:
        return
    data, work, _ = result

    t1, t2, t3, t4, t5 = st.tabs(["Overview", "Time & seasonality", "Stores", "Promo & holidays", "Relationships"])
    with t1:
        _tab_overview(data, work)
    with t2:
        _tab_time(work)
    with t3:
        _tab_stores(work)
    with t4:
        _tab_drivers(work)
    with t5:
        _tab_relationships(work)
