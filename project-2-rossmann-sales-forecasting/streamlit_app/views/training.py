"""Page 2: choose model, features and hyper-parameters; train through the API; inspect results."""
from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from charts import PALETTE, RED, show
from ui import safe

MODEL_LABELS = {"random_forest": "Random Forest", "lightgbm": "LightGBM", "mlp": "Keras MLP"}
METRIC_LABELS = {"rmse_log": "RMSE (logSales)", "mae": "MAE", "rmse": "RMSE", "wape": "WAPE", "r2": "R²"}


def _param_widgets(kind: str, specs: dict, ncols: int = 3) -> tuple[dict, bool]:
    """Build one input widget per tunable parameter in a grid. Returns (params, all_valid)."""
    params, valid = {}, True
    cols = st.columns(ncols)
    for i, (name, s) in enumerate(specs.items()):
        key = f"{kind}_{name}"
        with cols[i % ncols]:
            if s["type"] == "int" and s.get("nullable"):
                value = st.number_input(f"{name} (0 = unlimited)", 0, int(s["max"]), int(s["default"] or 0), 1, key=key)
                params[name] = int(value) or None
            elif s["type"] == "int":
                params[name] = int(st.number_input(name, int(s["min"]), int(s["max"]), int(s["default"]), 1, key=key))
            elif s["type"] == "float":
                params[name] = float(st.number_input(name, float(s["min"]), float(s["max"]), float(s["default"]),
                                                     float(s["default"]) / 2 or 0.01, format="%.6f", key=key))
            else:  # int_list
                text = st.text_input(f"{name} (comma separated)", ", ".join(map(str, s["default"])), key=key)
                try:
                    params[name] = [int(v) for v in text.replace(" ", "").split(",") if v]
                    if not params[name]:
                        raise ValueError
                except ValueError:
                    st.error(f"{name}: enter whole numbers separated by commas, e.g. 512, 256")
                    valid = False
    return params, valid


def _metrics_table(meta: dict) -> pd.DataFrame:
    rows = []
    for split in ("train", "validation", "test"):
        for who, source in (("model", meta["metrics"]), ("naive baseline", meta["baseline_metrics"])):
            row = {"split": split, "who": who}
            row.update({METRIC_LABELS[k]: v for k, v in source[split].items()})
            rows.append(row)
    return pd.DataFrame(rows)


def _show_results(meta: dict) -> None:
    st.subheader(f"Results: {meta['name']}")
    st.caption(f"{MODEL_LABELS.get(meta['kind'], meta['kind'])} · {meta['n_train_rows']:,} training rows · "
               f"trained in {meta['train_seconds']}s · features: {', '.join(meta['features'])}")
    st.dataframe(_metrics_table(meta).style.format({v: "{:.4f}" for v in METRIC_LABELS.values()}, na_rep="–"),
                 use_container_width=True, hide_index=True)
    st.caption("Open days only. Baseline = the store's mean training-period sales for that weekday. "
               "Test = 2015-04-01 onwards (never used for early stopping).")

    sample = meta.get("test_sample")
    if sample:
        df = pd.DataFrame(sample)
        a, b = st.columns(2)
        fig = px.scatter(df, x="actual", y="predicted", opacity=0.4, title="Actual vs predicted (test sample)")
        top = float(max(df["actual"].max(), df["predicted"].max()))
        fig.add_trace(go.Scatter(x=[0, top], y=[0, top], mode="lines", name="perfect", line={"dash": "dash"}))
        with a:
            show(fig, height=380)
        df["residual"] = df["predicted"] - df["actual"]
        with b:
            show(px.histogram(df, x="residual", nbins=60, color_discrete_sequence=[PALETTE[1]],
                              title="Residuals (predicted − actual, Sales scale)"), height=380)

    c, d = st.columns(2)
    if meta.get("feature_importance"):
        imp = pd.Series(meta["feature_importance"]).sort_values().reset_index()
        imp.columns = ["feature", "importance"]
        with c:
            show(px.bar(imp, x="importance", y="feature", orientation="h", color_discrete_sequence=[RED],
                        title="Feature importance (one-hot columns aggregated)"), height=380)
    else:
        c.info("Feature importance is available for Random Forest and LightGBM.")
    curve = meta.get("learning_curve")
    if curve:
        lc = pd.DataFrame({"iteration": range(1, len(curve["train"]) + 1),
                           "train": curve["train"], "validation": curve["validation"]})
        fig = px.line(lc.melt("iteration", var_name="set", value_name="loss"), x="iteration", y="loss",
                      color="set", title=f"Learning curve – {curve['metric']}")
        with d:
            show(fig, height=380)
    else:
        d.info("Learning curves are available for LightGBM and the MLP.")


def render(client) -> None:
    st.title("Model training")
    info = safe(client.data_info)
    if info is None:
        return

    c_kind, c_name = st.columns(2)
    kind = c_kind.selectbox("Model type", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
    name = c_name.text_input("Model name (optional)", "", help="Letters, digits, '_' or '-'. Default: type + timestamp")

    features = st.multiselect("Features", info["features"]["default"], default=info["features"]["default"])

    st.markdown("**Hyper-parameters**")
    params, valid = _param_widgets(kind, info["models"][kind])

    if st.button("Train Model", type="primary", disabled=not (valid and features)):
        payload = {"model_type": kind, "features": features, "params": params, "name": name or None}
        with st.spinner("Training… this can take a minute or more. Please keep this tab open."):
            result = safe(client.train, payload)
        if result:
            st.session_state["selected_model"] = result["name"]
            st.success(f"Trained '{result['name']}' in {result['train_seconds']}s")
    if not features:
        st.warning("Select at least one feature.")

    st.divider()
    models = safe(client.list_models)
    if not models:
        if models is not None:
            st.info("No trained models yet. Configure a model above and press **Train Model**.")
        return
    names = [m["name"] for m in models]
    default = st.session_state.get("selected_model")
    index = names.index(default) if default in names else len(names) - 1
    chosen = st.selectbox("Show results for", names, index=index)
    meta = safe(client.get_model, chosen)
    if meta:
        _show_results(meta)
        with st.expander("Danger zone"):
            if st.button(f"Delete model '{chosen}'"):
                if safe(client.delete_model, chosen):
                    st.session_state.pop("selected_model", None)
                    st.rerun()
