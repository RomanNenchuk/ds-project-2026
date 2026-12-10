import random

import pandas as pd
import plotly.express as px
import streamlit as st

from client.api_client import ApiError
from ui import components as C
from ui import theme as T

C.header("Model comparison", "Leaderboard of saved models against Lead-N and TextRank baselines on the held-out test documents.")
client = C.get_client()
C.require_api()
info = C.call(C.cached_info)
C.demo_banner(info)
models = C.call(client.list_models)
if not models:
    st.info("No saved models yet - train at least one on the **Model Training** page.")
    st.stop()

base_rouge = C.call(client.baselines)["systems"]
base_cls = C.call(client.get_model, models[0]["name"])["report"]["classification"]["baselines"]
LABEL = {"lead_n": "Lead-N", "textrank": "TextRank"}

rows = []
for m in models:
    rows.append({"System": m["name"], "Type": m["model_type"], "Features": len(m["feature_names"]),
                 "ROC-AUC": m["metrics"]["roc_auc"], "PR-AUC": m["metrics"]["pr_auc"], "F1": m["metrics"]["f1"],
                 "ROUGE-1": m["metrics"]["rouge1"], "ROUGE-2": m["metrics"]["rouge2"], "ROUGE-L": m["metrics"]["rougeL"],
                 "Train s": m["train_seconds"]})
for k, label in LABEL.items():
    c = base_cls[k]["test"]
    rows.append({"System": label, "Type": "baseline", "Features": None, "ROC-AUC": c["roc_auc"], "PR-AUC": c["pr_auc"],
                 "F1": c["f1"], "ROUGE-1": base_rouge[k]["rouge1"], "ROUGE-2": base_rouge[k]["rouge2"],
                 "ROUGE-L": base_rouge[k]["rougeL"], "Train s": None})
df = pd.DataFrame(rows).sort_values("ROUGE-L", ascending=False).reset_index(drop=True)
df["Features"] = df["Features"].map(lambda v: "-" if pd.isna(v) else f"{int(v)}")
df["Train s"] = df["Train s"].map(lambda v: "-" if pd.isna(v) else f"{v:.1f}")

st.subheader("Leaderboard")
num = ["ROC-AUC", "PR-AUC", "F1", "ROUGE-1", "ROUGE-2", "ROUGE-L"]
st.dataframe(df.style.format({c: "{:.3f}" for c in num})
             .highlight_max(subset=num, color="#E3EBF5"), hide_index=True, width="stretch")
st.caption("Sorted by ROUGE-L. Classification metrics: F1 at the validation-tuned threshold. Baselines are scored as classifiers "
           "with Lead score 1/(1+position) and TextRank score.")

colors = {r["System"]: T.PALETTE[i % len(T.PALETTE)] for i, r in enumerate(rows[: len(models)])} | T.BASELINE_COLORS
c1, c2 = st.columns(2)
for col, metrics, title in ((c1, ["ROUGE-1", "ROUGE-2", "ROUGE-L"], "Summary quality (ROUGE F1)"),
                            (c2, ["ROC-AUC", "PR-AUC", "F1"], "Sentence classification")):
    long = df.melt(id_vars="System", value_vars=metrics, var_name="metric", value_name="score")
    fig = px.bar(long, x="metric", y="score", color="System", barmode="group", color_discrete_map=colors, title=title)
    fig.update_yaxes(range=[0, 1])
    T.style(fig, 420)
    fig.update_layout(margin=dict(l=8, r=8, t=44, b=90),
                      legend=dict(orientation="h", y=-0.22, x=0, xanchor="left", yanchor="top"))
    col.plotly_chart(fig, width="stretch")

with st.expander("Manage saved models"):
    victim = st.selectbox("Delete model", [m["name"] for m in models])
    if st.button("Delete", type="secondary"):
        try:
            client.delete_model(victim)
            st.toast(f"Deleted '{victim}'")
            st.rerun()
        except ApiError as exc:
            C.show_error(exc)

st.divider()
st.subheader("Side-by-side summaries")
docs = C.call(client.documents, "test", None, 300)["items"]
by_id = {d["doc_id"]: d for d in docs}
if "cmp_docs" not in st.session_state:
    st.session_state["cmp_docs"] = [d["doc_id"] for d in docs[:2]]
a, b = st.columns([4, 1])
sel_docs = a.multiselect("Test articles (max 3)", list(by_id), key="cmp_docs", max_selections=3,
                         format_func=lambda i: f"{i} - {by_id[i]['title'][:60]}")
b.write("")
if b.button("Random sample"):
    st.session_state["cmp_docs"] = random.sample(list(by_id), k=min(2, len(by_id)))
    st.rerun()
c1, c2 = st.columns(2)
chosen = c1.multiselect("Models", [m["name"] for m in models], default=[m["name"] for m in models][:3])
n = c2.slider("Summary length N (0 = reference length)", 0, 10, 0)
thr = st.slider("FAISS similarity threshold (1.0 = off)", 0.30, 1.0, float(info["defaults"]["sim_threshold"]), 0.01, key="cmp_thr")

if st.button("Compare", type="primary", disabled=not sel_docs):
    with st.spinner("Summarizing..."):
        try:
            st.session_state["cmp_result"] = client.compare(dict(model_names=chosen, doc_ids=sel_docs, n_sentences=n or None,
                                                                 sim_threshold=thr, include_baselines=True))
        except ApiError as exc:
            C.show_error(exc)
for item in st.session_state.get("cmp_result", {}).get("items", []):
    with st.expander(f"{item['doc_id']} - {item['title'] or ''}", expanded=True):
        st.markdown(f"<div class='ref'><b>Reference summary</b><br>{item['reference'].replace(chr(10), ' ')}</div>", unsafe_allow_html=True)
        st.write("")
        systems = item["systems"]
        cols = st.columns(len(systems))
        for col, (name, s) in zip(cols, systems.items()):
            col.markdown(f"**{LABEL.get(name, name)}**")
            col.caption(f"R1 {s['rouge']['rouge1']:.2f} - R2 {s['rouge']['rouge2']:.2f} - RL {s['rouge']['rougeL']:.2f}")
            col.write(s["summary"])
