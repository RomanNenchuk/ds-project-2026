"""Streamlit frontend. Talks to the ML microservice ONLY through ``api_client`` (REST)."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import eda
from api_client import ApiClient, ApiError
from theme import REFERENCE_LINE_COLOR, apply_theme
from ui_common import safe

st.set_page_config(page_title="Real Estate Price Prediction (REST)", layout="wide")
apply_theme()

MODEL_LABELS = {"Random Forest": "random_forest", "XGBoost": "xgboost", "LightGBM": "lightgbm"}


def to_records(df: pd.DataFrame) -> list[dict]:
    """DataFrame -> JSON-safe records (NaN -> None)."""
    return df.astype(object).where(df.notna(), None).to_dict("records")


def metric_row(m: dict) -> None:
    c = st.columns(4)
    c[0].metric("MAE", f"${m['MAE']:,.0f}")
    c[1].metric("RMSE", f"${m['RMSE']:,.0f}")
    c[2].metric("R²", f"{m['R2']:.4f}")
    c[3].metric("MAPE", f"{m['MAPE']:.2f}%")


def actual_vs_pred_plots(y_true, y_pred, title: str = "") -> None:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    c1, c2 = st.columns(2)
    fig = px.scatter(x=y_true, y=y_pred, opacity=0.4, title=f"Actual vs Predicted {title}",
                     labels={"x": "Actual price", "y": "Predicted price"})
    lo, hi = y_true.min(), y_true.max()
    fig.add_trace(go.Scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Perfect", line=dict(dash="dash", color=REFERENCE_LINE_COLOR)))
    c1.plotly_chart(fig, width="stretch")
    fig = px.scatter(x=y_pred, y=y_true - y_pred, opacity=0.4, title="Residuals",
                     labels={"x": "Predicted price", "y": "Residual"})
    fig.add_hline(y=0, line_dash="dash", line_color=REFERENCE_LINE_COLOR)
    c2.plotly_chart(fig, width="stretch")


# ------------------------------------------------------------------ sidebar
def show_status(slot, model_ready: bool) -> None:
    """Sidebar status line (rendered into a placeholder so it can be refreshed after training)."""
    slot.success("API online" + (" · model ready ✅" if model_ready else " · no model yet"))


def sidebar(api: ApiClient):
    """Render the sidebar. Returns (health, status_placeholder); health is None if the API is unreachable."""
    st.sidebar.title("ML service")
    st.sidebar.caption(f"API: `{api.base_url}`")
    try:
        health = api.health()
    except ApiError as e:
        st.sidebar.error(str(e))
        return None, None
    slot = st.sidebar.empty()
    show_status(slot, health["model_available"])

    @st.fragment(run_every=5)
    def resources():
        st.subheader("Resource usage")
        try:
            r = api.resources()
        except ApiError:
            st.caption("resources unavailable")
            return
        st.caption(f"CPU {r['cpu_percent']:.0f}% ({r['cpu_count']} cores)")
        st.progress(min(r["cpu_percent"] / 100, 1.0))
        st.caption(f"RAM {r['ram_used_gb']}/{r['ram_total_gb']} GB · API process {r['process_rss_mb']} MB")
        st.progress(min(r["ram_percent"] / 100, 1.0))
        if r["gpus"]:
            for g in r["gpus"]:
                st.caption(f"GPU {g['name']}: {g['util_percent']:.0f}% · {g['mem_used_mb']:.0f}/{g['mem_total_mb']:.0f} MB")
                st.progress(min(g["util_percent"] / 100, 1.0))
        else:
            st.caption("GPU: not detected")

    with st.sidebar:
        resources()
    return health, slot


# --------------------------------------------------------------------- tabs
def tab_training(api: ApiClient, schema: dict) -> None:
    feats_all = [f["name"] for f in schema["features"]]
    st.subheader("1. Features")
    features = st.multiselect("Features used for training", feats_all, default=schema["default_training_features"])
    st.subheader("2. Model")
    label = st.selectbox("Model", list(MODEL_LABELS))
    mt = MODEL_LABELS[label]
    info = next(m for m in schema["models"] if m["model_type"] == mt)
    if not info["installed"]:
        st.warning(f"`{mt}` is not installed on the API host (pip install {mt}).")
    p: dict = {}
    d = info["default_params"]
    with st.expander("Hyperparameters"):
        p["n_estimators"] = st.slider("n_estimators", 50, 800, int(d["n_estimators"]), step=50)
        if mt == "random_forest":
            md = st.selectbox("max_depth", ["None", 5, 10, 15, 20, 30])
            p["max_depth"] = None if md == "None" else int(md)
            p["min_samples_split"] = st.slider("min_samples_split", 2, 20, 2)
            p["min_samples_leaf"] = st.slider("min_samples_leaf", 1, 20, 1)
        else:
            p["learning_rate"] = st.slider("learning_rate", 0.01, 0.3, float(d["learning_rate"]))
            if mt == "xgboost":
                p["max_depth"] = st.slider("max_depth", 2, 15, int(d["max_depth"]))
            else:
                p["num_leaves"] = st.slider("num_leaves", 8, 128, int(d["num_leaves"]))
    st.subheader("3. Validation")
    method = st.radio("Method", ["holdout", "kfold"], horizontal=True,
                      format_func=lambda x: "80/20 holdout" if x == "holdout" else "K-fold CV")
    val = {"method": method}
    if method == "holdout":
        val["test_size"] = st.slider("Test size", 0.1, 0.4, 0.2, step=0.05)
    else:
        val["n_splits"] = st.slider("Folds", 3, 10, 5)

    if st.button("🚀 Train Model", type="primary", disabled=not features):
        with st.spinner(f"Training {label} via REST API… (this may take a while)"):
            res = safe(api.train, {"model_type": mt, "features": features, "params": p, "validation": val})
        if res:
            st.session_state["train_result"] = res
            st.success(f"Training complete in {res['duration_sec']}s. Model saved on the server.")

    res = st.session_state.get("train_result")
    if not res:
        st.info("No training result in this session. Configure and press 'Train Model'.")
        return
    st.divider()
    st.caption(f"{res['model_type']} · {res['validation_method']} · {res['n_train_rows']:,} rows · {res['trained_at']}")
    metric_row(res["metrics"])
    if len(res["fold_metrics"]) > 1:
        with st.expander("Per-fold metrics"):
            st.dataframe(pd.DataFrame(res["fold_metrics"]), width="stretch")
    actual_vs_pred_plots(res["y_true_sample"], res["y_pred_sample"], "(validation sample)")
    fi = pd.DataFrame(res["feature_importance"]).head(20)
    st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h", title="Top features (grouped)")
                    .update_layout(yaxis=dict(autorange="reversed")), width="stretch")


def _input(feature: dict, key: str):
    name, kind, default, vals = feature["name"], feature["kind"], feature["default"], feature["values"]
    if kind == "categorical":
        return st.selectbox(name, vals, key=key) if vals else st.text_input(name, str(default or ""), key=key)
    if kind == "binary":
        return int(st.checkbox(name, value=bool(default), key=key))
    return st.number_input(name, value=float(default or 0.0), key=key)


def tab_prediction(api: ApiClient, schema: dict, info: dict) -> None:
    fmap = {f["name"]: f for f in schema["features"]}
    model_feats = info["features"]
    t1, t2, t3 = st.tabs(["🏡 Single", "📁 Batch", "🔬 Sensitivity"])
    with t1:
        cols, values = st.columns(3), {}
        for i, name in enumerate(model_feats):
            with cols[i % 3]:
                values[name] = _input(fmap[name], f"in_{name}")
        if st.button("Predict price", type="primary"):
            r = safe(api.predict, values)
            if r:
                st.success(f"### Predicted price: ${r['predicted_price']:,.0f}")
                st.session_state["last_inputs"] = values
    with t2:
        st.caption(f"CSV must contain: {', '.join(model_feats)}")
        up = st.file_uploader("Upload CSV", type=["csv"], key="batch_up")
        if up is not None:
            df = pd.read_csv(up)
            preds: list[float] = []
            with st.spinner("Predicting via REST API…"):
                for i in range(0, len(df), 5000):   # chunks keep requests small
                    r = safe(api.predict_batch, to_records(df.iloc[i:i + 5000]))
                    if r is None:
                        break
                    preds += r["predictions"]
            if len(preds) == len(df):
                out = df.assign(predicted_price=preds)
                st.dataframe(out.head(50), width="stretch")
                st.download_button("⬇️ Download predictions", out.to_csv(index=False).encode(), "predictions.csv", "text/csv")
                if "price" in out:
                    st.plotly_chart(px.scatter(out, x="price", y="predicted_price", opacity=0.4,
                                               title="Actual vs Predicted (batch)"), width="stretch")
    with t3:
        base = st.session_state.get("last_inputs") if st.radio(
            "Base values", ["Dataset median/mode", "Last single-prediction inputs"], horizontal=True
        ).startswith("Last") else None
        feature = st.selectbox("Feature to vary", [f for f in model_feats if fmap[f]["kind"] != "binary"])
        n = st.slider("Points (numerical)", 10, 60, 30)
        r = safe(api.sensitivity, feature, base, n)
        if r:
            df = pd.DataFrame({feature: r["values"], "predicted_price": r["predicted_prices"]})
            fig = px.line(df, x=feature, y="predicted_price", markers=True) if r["kind"] == "numerical" \
                else px.bar(df, x=feature, y="predicted_price")
            st.plotly_chart(fig, width="stretch")
            st.dataframe(df, width="stretch")


def tab_analytics(api: ApiClient, schema: dict) -> None:
    t1, t2, t3 = st.tabs(["📦 Aggregation", "⭐ Feature importance", "🎯 Model validation"])
    with t1:
        col = st.selectbox("Group by", schema["aggregation_columns"])
        rows = safe(api.aggregate, col)
        if rows:
            agg = pd.DataFrame(rows)
            st.dataframe(agg, width="stretch")
            st.download_button("⬇️ CSV", agg.to_csv(index=False).encode(), f"aggregation_{col}.csv", "text/csv")
            a, b = st.columns(2)
            a.plotly_chart(px.bar(agg.head(20), x=col, y=["mean_actual_price", "mean_predicted_price"], barmode="group"),
                           width="stretch")
            b.plotly_chart(px.bar(agg.head(20), x=col, y="mean_pct_error"), width="stretch")
    with t2:
        grouped = st.radio("View", ["Grouped", "Raw (post-encoding)"], horizontal=True) == "Grouped"
        fi = safe(api.importance, grouped)
        if fi:
            df = pd.DataFrame(fi)
            top = st.slider("Top N", 5, min(50, len(df)), min(20, len(df))) if len(df) > 5 else len(df)
            st.plotly_chart(px.bar(df.head(top), x="importance", y="feature", orientation="h")
                            .update_layout(yaxis=dict(autorange="reversed")), width="stretch")
    with t3:
        v = safe(api.validate_model)
        if v:
            st.caption(f"Evaluated on the full dataset ({v['n_rows']:,} rows, in-sample).")
            metric_row(v["metrics"])
            actual_vs_pred_plots(v["y_true_sample"], v["y_pred_sample"])
            st.plotly_chart(px.histogram(x=v["pct_residuals_sample"], nbins=60, title="% residuals",
                                         labels={"x": "% residual"}), width="stretch")


def tab_data(api: ApiClient) -> None:
    st.subheader("Generate synthetic data")
    c = st.columns([1, 1, 1], vertical_alignment="bottom")
    n = c[0].number_input("Rows", 100, 200000, 20000, step=1000)
    seed = c[1].number_input("Seed", 0, 10**6, 42)
    if c[2].button("Generate", use_container_width=True):
        with st.spinner("Generating via REST API…"):
            if safe(api.generate_data, int(n), int(seed)):
                st.session_state.pop("schema", None)
                st.success("New dataset is active. Retrain the model to use it.")
    st.subheader("Upload CSV")
    up = st.file_uploader("CSV with the same columns as the generated dataset", type=["csv"], key="data_up")
    if up is not None and st.button("Use uploaded dataset"):
        if safe(api.upload_data, up.name, up.getvalue()):
            st.session_state.pop("schema", None)
            st.success("Dataset uploaded. Retrain the model to use it.")
    summ = safe(api.data_summary)   # after the actions above, so it always shows the current dataset
    if summ:
        st.caption("Active dataset")
        st.json({k: summ[k] for k in ("path", "rows")})


def tab_logs(api: ApiClient) -> None:
    @st.fragment(run_every=3)
    def view():
        rows = safe(api.logs, 100)
        if rows is not None:
            df = pd.DataFrame(rows)
            st.dataframe(df, width="stretch", hide_index=True) if not df.empty else st.info("No calls yet.")
    st.caption("Recent calls received by the API (auto-refresh every 3 s).")
    view()


# --------------------------------------------------------------------- main
def main() -> None:
    api = ApiClient(os.getenv("API_URL", "http://127.0.0.1:8000"))
    st.title("🏠 Real Estate Price Prediction — REST microservice")
    health, status = sidebar(api)
    if health is None:
        st.error("Cannot reach the ML service. Start it with `uvicorn api.main:app --port 8000` and reload.")
        return

    tabs = st.tabs(["📊 EDA", "🛠️ Training", "🔮 Prediction", "📈 Analytics", "🗄️ Data", "🧾 API logs"])

    # NOTE: the order of execution differs from the visual order on purpose. Data and Training change server
    # state, so they run first; the other tabs then already see the new dataset / model in the same script run.
    # This avoids st.rerun(), which would throw the user back to the first tab.
    with tabs[4]:
        tab_data(api)
    if "schema" not in st.session_state:
        st.session_state["schema"] = safe(api.schema)
    schema = st.session_state["schema"]
    if schema is None:
        return
    with tabs[1]:
        tab_training(api, schema)
    info = safe(api.model_info) or {"model_available": False}
    show_status(status, info["model_available"])

    with tabs[0]:
        eda.render(api, schema)
    with tabs[2]:
        tab_prediction(api, schema, info) if info["model_available"] else st.warning("Train a model first.")
    with tabs[3]:
        tab_analytics(api, schema) if info["model_available"] else st.warning("Train a model first.")
    with tabs[5]:
        tab_logs(api)


main()
