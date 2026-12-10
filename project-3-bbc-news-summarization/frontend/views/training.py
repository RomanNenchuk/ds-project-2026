import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from client.api_client import ApiError
from ui import components as C
from ui import theme as T

C.header("Model training", "Train on explicit request only. Metrics are computed on the held-out validation/test documents.")
client = C.get_client()
C.require_api()
info = C.call(C.cached_info)
C.demo_banner(info)
catalog = C.call(C.cached_features_catalog)
groups = catalog["groups"]

MODEL_LABELS = {"lightgbm": "LightGBM", "random_forest": "Random Forest", "logistic_regression": "Logistic Regression"}
col_form, col_info = st.columns([3, 2], gap="large")

with col_form:
    mtype = st.selectbox("Model type", list(MODEL_LABELS), format_func=MODEL_LABELS.get)
    with st.form("train_form"):
        name = st.text_input("Model name", value=f"{mtype}_v1", help="Letters, digits, - and _. Saved models coexist.")
        fg = st.multiselect("Feature groups", list(groups), default=list(groups), format_func=lambda g: groups[g]["label"])
        st.markdown("**Hyperparameters**")
        hp: dict = {}
        a, b = st.columns(2)
        if mtype == "random_forest":
            hp["n_estimators"] = a.slider("Trees", 50, 600, 200, 25)
            hp["max_depth"] = b.slider("Max depth", 2, 40, 12)
            hp["min_samples_leaf"] = a.slider("Min samples per leaf", 1, 30, 3)
            hp["max_features"] = b.selectbox("Max features", ["sqrt", "log2"])
        elif mtype == "lightgbm":
            hp["n_estimators"] = a.slider("Max boosting rounds", 50, 2000, 500, 50)
            hp["learning_rate"] = b.select_slider("Learning rate", [0.01, 0.02, 0.05, 0.1, 0.2, 0.3], value=0.05)
            hp["num_leaves"] = a.slider("Leaves", 4, 128, 31)
            hp["max_depth"] = b.slider("Max depth (-1 = unlimited)", -1, 20, -1)
            hp["min_child_samples"] = a.slider("Min child samples", 5, 100, 20)
            hp["subsample"] = b.slider("Row subsample", 0.5, 1.0, 0.8, 0.05)
            hp["colsample_bytree"] = a.slider("Column subsample", 0.5, 1.0, 0.8, 0.05)
            hp["reg_lambda"] = b.slider("L2 regularisation", 0.0, 20.0, 1.0, 0.5)
            hp["early_stopping_rounds"] = a.slider("Early stopping rounds (0 = off)", 0, 100, 30)
        else:
            hp["C"] = a.select_slider("Inverse regularisation C", [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0], value=1.0)
            hp["max_iter"] = b.slider("Max iterations", 100, 2000, 300, 100)
            cw = a.selectbox("Class weight", ["balanced", "none"])
            hp["class_weight"] = None if cw == "none" else cw
        thr = st.slider("FAISS similarity threshold for summary evaluation", 0.30, 1.0, float(info["defaults"]["sim_threshold"]), 0.01)
        overwrite = st.checkbox("Overwrite if a model with this name exists")
        go_train = st.form_submit_button("Train model", type="primary")

with col_info:
    st.markdown("**Feature groups**")
    for g, v in groups.items():
        st.markdown(f"<span class='pill'>{v['label']}</span> <span style='color:#6B7785;font-size:.85rem'>{v['description']}</span>",
                    unsafe_allow_html=True)
    st.caption("Fitted components (TF-IDF, SVD, scaler) always use the train split only; the F1 threshold is tuned on validation.")

if go_train:
    if not fg:
        st.error("Select at least one feature group.")
    else:
        payload = dict(name=name.strip(), model_type=mtype, feature_groups=fg, hyperparams=hp,
                       eval_sim_threshold=thr, overwrite=overwrite)
        with st.spinner("Training on the API (the first run also builds the feature table)..."):
            try:
                res = client.train(payload)
                st.session_state["view_model"] = res["meta"]["name"]
                st.toast(f"Saved model '{res['meta']['name']}'")
            except ApiError as exc:
                if exc.status == 409 and "exists" in exc.message:
                    st.warning(f"{exc.message}. Tick **Overwrite** or choose another name.")
                else:
                    C.show_error(exc)

st.divider()
models = C.call(client.list_models)
if not models:
    st.info("No trained models yet. Configure a model above and press **Train model**.")
    st.stop()

names = [m["name"] for m in models]
default = names.index(st.session_state["view_model"]) if st.session_state.get("view_model") in names else 0
chosen = st.selectbox("Inspect saved model", names, index=default)
detail = C.call(client.get_model, chosen)
meta, rep = detail["meta"], detail["report"]
cls, summ = rep["classification"], rep["summarization"]["systems"]

st.subheader(chosen)
st.caption(f"{MODEL_LABELS[meta['model_type']]} - {len(meta['feature_names'])} features - trained in {meta['train_seconds']}s - "
           f"decision threshold {meta['threshold']:.3f} (tuned on validation)")
m = st.columns(6)
t = cls["test"]
m[0].metric("ROC-AUC", C.pct(t["roc_auc"]))
m[1].metric("PR-AUC", C.pct(t["pr_auc"]))
m[2].metric("F1", C.pct(t["f1"]))
lead = summ["lead_n"]
for i, (key, label) in enumerate(C.METRICS):
    m[3 + i].metric(label, C.pct(summ["model"][key]), delta=f"{summ['model'][key] - lead[key]:+.3f} vs Lead-N")
st.caption(f"Test split ({rep['summarization']['n_docs']} documents). Summary length N = reference summary length; "
           f"FAISS threshold {rep['summarization']['sim_threshold']}.")

t1, t2, t3, t4 = st.tabs(["ROUGE vs baselines", "ROC / PR", "Confusion & importance", "Learning curves"])
with t1:
    rows = [dict(system=C.SYSTEM_LABELS[k], metric=lbl, score=summ[k][mk]) for k in C.SYSTEM_LABELS for mk, lbl in C.METRICS]
    import plotly.express as px
    colors = {C.SYSTEM_LABELS["model"]: T.ACCENT, C.SYSTEM_LABELS["model_no_dedup"]: "#8FA6C4",
              "Lead-N": T.BASELINE_COLORS["Lead-N"], "TextRank": T.BASELINE_COLORS["TextRank"]}
    fig = px.bar(pd.DataFrame(rows), x="metric", y="score", color="system", barmode="group", color_discrete_map=colors,
                 title="ROUGE F1 on test documents", text_auto=".3f")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_yaxes(range=[0, 1])
    st.plotly_chart(T.style(fig, 380), width="stretch")
    tab = [dict(System=C.SYSTEM_LABELS[k], **{lbl: summ[k][mk] for mk, lbl in C.METRICS}) for k in C.SYSTEM_LABELS]
    st.dataframe(pd.DataFrame(tab).style.format({l: "{:.3f}" for _, l in C.METRICS}), hide_index=True, width="stretch")
with t2:
    c1, c2 = st.columns(2)
    roc, pr = rep["curves"]["roc"], rep["curves"]["pr"]
    f = go.Figure(go.Scatter(x=roc["fpr"], y=roc["tpr"], mode="lines", line=dict(color=T.ACCENT, width=2), name="model"))
    f.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line=dict(color=T.MUTED, dash="dot"))
    f.update_layout(title=f"ROC (test) - AUC {C.pct(t['roc_auc'])}", xaxis_title="False positive rate", yaxis_title="True positive rate")
    c1.plotly_chart(T.style(f, 340, legend=False), width="stretch")
    f = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines", line=dict(color=T.ACCENT, width=2)))
    f.add_hline(y=t["positive_rate"], line=dict(color=T.MUTED, dash="dot"))
    f.update_layout(title=f"Precision-recall (test) - AP {C.pct(t['pr_auc'])}", xaxis_title="Recall", yaxis_title="Precision")
    c2.plotly_chart(T.style(f, 340, legend=False), width="stretch")
    rows = [dict(System="Model", Split=sp, **{k: cls[sp][k] for k in ("roc_auc", "pr_auc", "f1")}) for sp in ("val", "test")]
    for b, label in (("lead_n", "Lead-N"), ("textrank", "TextRank")):
        rows += [dict(System=label, Split=sp, **{k: cls["baselines"][b][sp][k] for k in ("roc_auc", "pr_auc", "f1")}) for sp in ("val", "test")]
    st.dataframe(pd.DataFrame(rows).style.format({k: "{:.3f}" for k in ("roc_auc", "pr_auc", "f1")}), hide_index=True, width="stretch")
with t3:
    c1, c2 = st.columns([2, 3])
    cm = rep["confusion_matrix"]
    f = go.Figure(go.Heatmap(z=cm, x=["pred 0", "pred 1"], y=["true 0", "true 1"], text=cm, texttemplate="%{text}",
                             colorscale=[[0, "#F6F7F9"], [1, T.ACCENT]], showscale=False))
    f.update_yaxes(autorange="reversed")
    f.update_layout(title="Confusion matrix (test)")
    c1.plotly_chart(T.style(f, 360, legend=False), width="stretch")
    imp = pd.Series(rep["feature_importance"]).sort_values()
    imp = (imp / imp.sum()).tail(20)
    f = go.Figure(go.Bar(x=imp.values, y=imp.index, orientation="h", marker_color=T.ACCENT))
    f.update_layout(title="Feature importance (normalised)")
    f.update_xaxes(tickformat=".0%")
    c2.plotly_chart(T.style(f, 360, legend=False), width="stretch")
with t4:
    lc = rep.get("learning_curves")
    if not lc:
        st.info("Learning curves are recorded for LightGBM models only.")
    else:
        c1, c2 = st.columns(2)
        for col, metric, title in ((c1, "binary_logloss", "Log-loss"), (c2, "auc", "ROC-AUC")):
            f = go.Figure()
            for split, color in (("train", T.MUTED), ("valid", T.ACCENT)):
                f.add_scatter(y=lc[split][metric], mode="lines", name=split, line=dict(color=color, width=2))
            bi = rep.get("best_iteration")
            if bi:
                f.add_vline(x=bi - 1, line=dict(color="#E07A5F", dash="dot"), annotation_text=f"best iteration {bi}")
            f.update_layout(title=title, xaxis_title="Boosting round")
            col.plotly_chart(T.style(f, 340), width="stretch")
