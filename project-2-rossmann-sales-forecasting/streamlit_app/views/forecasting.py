"""Page 4: holdout forecast and scenario forecast (both through POST /forecast)."""
from __future__ import annotations

import datetime as dt

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from charts import PALETTE, RED, show
from ui import require_models, safe

METRIC_COLS = {"mae": "MAE", "rmse": "RMSE", "wape": "WAPE", "r2": "R²", "rmse_log": "RMSE (logSales)"}


def _holdout_tab(client, models: list[dict], info: dict) -> None:
    lo, hi = pd.Timestamp(info["test_range"][0]).date(), pd.Timestamp(info["test_range"][1]).date()
    c1, c2, c3 = st.columns([1, 2, 2])
    model = c1.selectbox("Model", [m["name"] for m in models], key="ho_model")
    stores = c2.multiselect("Stores", info["stores"], default=info["stores"][:2], key="ho_stores")
    dates = c3.date_input("Date range (2015)", (lo, hi), min_value=lo, max_value=hi, key="ho_dates")
    if len(dates) != 2 or not stores:
        st.info("Pick at least one store and a start and end date.")
        return
    if st.button("Run holdout forecast", type="primary"):
        with st.spinner("Forecasting…"):
            res = safe(client.forecast, {"model": model, "stores": stores,
                                         "start_date": str(dates[0]), "end_date": str(dates[1])})
        if res:
            st.session_state["holdout_result"] = res
    res = st.session_state.get("holdout_result")
    if not res:
        return

    df = pd.DataFrame(res["forecasts"])
    fig = go.Figure()
    for store, g in df.groupby("store"):
        fig.add_trace(go.Scatter(x=g["date"], y=g["actual"], name=f"store {store} actual", line={"dash": "dot"}))
        fig.add_trace(go.Scatter(x=g["date"], y=g["forecast"], name=f"store {store} forecast"))
    fig.update_layout(title=f"Actual vs forecast – {res['model']}", xaxis_title="Date", yaxis_title="Sales")
    show(fig)

    m = res["metrics"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Forecast total", f"{df['forecast'].sum():,.0f}")
    k2.metric("Actual total", f"{df['actual'].sum():,.0f}")
    if df["actual"].sum():
        k3.metric("Total error", f"{(df['forecast'].sum() / df['actual'].sum() - 1) * 100:+.1f}%")
    rows = [{"store": s, **v} for s, v in m["per_store"].items()] + [{"store": "TOTAL (all selected, daily sum)", **m["total"]}]
    table = pd.DataFrame(rows).rename(columns=METRIC_COLS)
    st.dataframe(table.style.format({c: "{:.4f}" for c in METRIC_COLS.values()}, na_rep="–"),
                 use_container_width=True, hide_index=True)
    st.caption("Per-store metrics use open days only; the total row compares daily sums across the selected stores.")
    st.download_button("Download forecast as CSV", df.to_csv(index=False).encode("utf-8"),
                       file_name="holdout_forecast.csv", mime="text/csv")


def _scenario_tab(client, models: list[dict], info: dict) -> None:
    hi = pd.Timestamp(info["test_range"][1]).date()
    c1, c2 = st.columns([1, 2])
    model = c1.selectbox("Model", [m["name"] for m in models], key="sc_model")
    store = c1.selectbox("Store", info["stores"], key="sc_store")
    start_default = hi + dt.timedelta(days=1)
    dates = c2.date_input("Future date range", (start_default, start_default + dt.timedelta(days=13)),
                          min_value=dt.date(2013, 1, 1), key="sc_dates")
    st.markdown("**Settings for the whole range** (override single days in the table below)")
    a, b, c, d = st.columns(4)
    promo = a.selectbox("Promo", [0, 1], key="sc_promo")
    school = b.selectbox("SchoolHoliday", [0, 1], key="sc_school")
    state = c.selectbox("StateHoliday", info["state_holiday_values"], key="sc_state")
    is_open = d.selectbox("Open", [1, 0], key="sc_open")
    if len(dates) != 2:
        st.info("Pick both a start and an end date.")
        return

    base = pd.DataFrame({"Date": pd.date_range(dates[0], dates[1]).date, "Promo": promo,
                         "SchoolHoliday": school, "StateHoliday": state, "Open": is_open})
    signature = f"{store}-{dates[0]}-{dates[1]}-{promo}-{school}-{state}-{is_open}"  # new defaults reset the editor
    edited = st.data_editor(
        base, key=f"sc_editor_{signature}", hide_index=True, use_container_width=True, disabled=["Date"],
        column_config={
            "Promo": st.column_config.SelectboxColumn(options=[0, 1]),
            "SchoolHoliday": st.column_config.SelectboxColumn(options=[0, 1]),
            "StateHoliday": st.column_config.SelectboxColumn(options=info["state_holiday_values"]),
            "Open": st.column_config.SelectboxColumn(options=[0, 1]),
        },
    )

    def payload(promo_all: int | None = None) -> dict:
        overrides = []
        for (_, b_row), (_, e_row) in zip(base.iterrows(), edited.iterrows()):
            if not b_row.equals(e_row):
                ov = {"date": pd.Timestamp(e_row["Date"]).date().isoformat(), "school_holiday": int(e_row["SchoolHoliday"]),
                      "state_holiday": str(e_row["StateHoliday"]), "open": int(e_row["Open"])}
                if promo_all is None:
                    ov["promo"] = int(e_row["Promo"])
                overrides.append(ov)
        return {"model": model, "stores": [store], "start_date": str(dates[0]), "end_date": str(dates[1]),
                "scenario": {"promo": promo if promo_all is None else promo_all, "school_holiday": school,
                             "state_holiday": state, "open": is_open, "overrides": overrides}}

    if st.button("Run scenario forecast", type="primary"):
        with st.spinner("Forecasting three variants…"):
            results = {label: safe(client.forecast, p) for label, p in
                       (("as configured", payload()), ("Promo on every day", payload(1)), ("Promo off every day", payload(0)))}
        if all(results.values()):
            st.session_state["scenario_result"] = results
    results = st.session_state.get("scenario_result")
    if not results:
        return

    fig = go.Figure()
    for label, res in results.items():
        df = pd.DataFrame(res["forecasts"])
        fig.add_trace(go.Scatter(x=df["date"], y=df["forecast"], name=label, mode="lines+markers"))
    fig.update_layout(title="Scenario forecast (daily sales)", xaxis_title="Date", yaxis_title="Sales")
    show(fig)

    totals = {label: sum(r["forecast"] for r in res["forecasts"]) for label, res in results.items()}
    on, off = totals["Promo on every day"], totals["Promo off every day"]
    st.dataframe(pd.DataFrame({"scenario": list(totals), "total forecast sales": [round(v, 1) for v in totals.values()]}),
                 hide_index=True, use_container_width=True)
    if off > 0:
        st.metric("Effect of switching Promo on (vs off) for the whole range", f"{on - off:,.0f}", f"{(on / off - 1) * 100:+.1f}%")
    st.caption("Closed days (Open = 0) always forecast 0, so they add nothing to either total.")
    csv = pd.DataFrame(results["as configured"]["forecasts"]).to_csv(index=False).encode("utf-8")
    st.download_button("Download scenario forecast as CSV", csv, file_name="scenario_forecast.csv", mime="text/csv")


def render(client) -> None:
    st.title("Forecasting")
    models = require_models(client)
    if not models:
        return
    info = safe(client.data_info)
    if not info:
        return
    holdout, scenario = st.tabs(["Holdout forecast", "Scenario forecast"])
    with holdout:
        _holdout_tab(client, models, info)
    with scenario:
        _scenario_tab(client, models, info)
