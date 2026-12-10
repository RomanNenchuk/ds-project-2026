"""Page 3: compare all trained models."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from charts import PALETTE, RED, show
from ui import require_models, safe

METRICS = {"wape": "WAPE", "mae": "MAE", "rmse": "RMSE", "rmse_log": "RMSE (logSales)", "r2": "R²"}


def render(client) -> None:
    st.title("Model comparison")
    models = require_models(client)
    if not models:
        return

    rows = []
    for m in models:
        row = {"model": m["name"], "type": m["kind"], "features": len(m["features"]), "train_s": m["train_seconds"]}
        for split in ("validation", "test"):
            for key, label in METRICS.items():
                row[f"{split[:4]} {label}"] = m["metrics"][split][key]
        rows.append(row)
    base = models[0]["baseline_metrics"]  # identical for every model (depends on the data only)
    baseline_row = {"model": "naive baseline", "type": "baseline", "features": None, "train_s": None}
    for split in ("validation", "test"):
        for key, label in METRICS.items():
            baseline_row[f"{split[:4]} {label}"] = base[split][key]
    table = pd.DataFrame(rows + [baseline_row])
    best = min(models, key=lambda m: (m["metrics"]["test"]["wape"] is None, m["metrics"]["test"]["wape"] or 0))
    best_wape, base_wape = best["metrics"]["test"]["wape"], base["test"]["wape"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Best model (lowest test WAPE)", best["name"])
    if best_wape is not None and base_wape:
        k2.metric("Test WAPE", f"{best_wape * 100:.1f}%", f"{(best_wape / base_wape - 1) * 100:+.1f}% vs naive baseline",
                  delta_color="inverse")
        k3.metric("Naive baseline WAPE", f"{base_wape * 100:.1f}%")
    st.caption("WAPE = total absolute error / total actual sales (lower is better). "
               "The naive baseline is the store's training-period mean for that weekday — a model must beat it to be useful.")
    st.dataframe(table.style.format({c: "{:.4f}" for c in table.columns if c.startswith(("vali", "test"))}, na_rep="–"),
                 use_container_width=True, hide_index=True)

    metric_key = st.selectbox("Metric for the bar chart", list(METRICS), format_func=METRICS.get)
    bars = []
    for m in models:
        for split in ("validation", "test"):
            bars.append({"model": m["name"], "split": split, "value": m["metrics"][split][metric_key]})
    for split in ("validation", "test"):
        bars.append({"model": "naive baseline", "split": split, "value": base[split][metric_key]})
    show(px.bar(pd.DataFrame(bars), x="model", y="value", color="split", barmode="group",
                           color_discrete_map={"validation": PALETTE[1], "test": RED},
                           title=f"{METRICS[metric_key]} on validation and test"))

    st.subheader("Actual vs predicted for one store")
    info = safe(client.data_info)
    if not info:
        return
    lo, hi = pd.Timestamp(info["test_range"][0]).date(), pd.Timestamp(info["test_range"][1]).date()
    c1, c2, c3 = st.columns([1, 2, 3])
    store = c1.selectbox("Store", info["stores"])
    dates = c2.date_input("Date range", (lo, hi), min_value=lo, max_value=hi)
    names = [m["name"] for m in models]
    chosen = c3.multiselect("Models", names, default=names)
    if len(dates) != 2 or not chosen:
        st.info("Pick a date range and at least one model.")
        return

    fig, actual_added = go.Figure(), False
    for name in chosen:
        res = safe(client.forecast, {"model": name, "stores": [store], "start_date": str(dates[0]), "end_date": str(dates[1])})
        if not res:
            return
        df = pd.DataFrame(res["forecasts"])
        if not actual_added:
            fig.add_trace(go.Scatter(x=df["date"], y=df["actual"], name="actual", line={"color": "#111827", "width": 3}))
            actual_added = True
        fig.add_trace(go.Scatter(x=df["date"], y=df["forecast"], name=name, mode="lines"))
    fig.update_layout(title=f"Store {store}: daily sales", xaxis_title="Date", yaxis_title="Sales")
    show(fig)
