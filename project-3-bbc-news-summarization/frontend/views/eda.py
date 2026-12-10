import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from ui import components as C
from ui import theme as T

C.header("Data exploration", "Corpus statistics, lead bias, sentence features and category vocabulary (train split where noted).")
C.require_api()
info = C.call(C.cached_info)
C.demo_banner(info)

cats = st.multiselect("Categories", info["categories"], default=info["categories"])
if not cats:
    st.info("Select at least one category.")
    st.stop()
eda = C.call(C.cached_eda, tuple(cats))
s = eda["stats"]
docs = pd.DataFrame(eda["documents"])

k = st.columns(6)
k[0].metric("Documents", f"{s['n_docs']:,}")
k[1].metric("Sentences", f"{s['n_sentences']:,}")
k[2].metric("Summary sentences", f"{s['positive_rate']:.1%}", help="Share of source sentences labelled is_summary=1")
k[3].metric("Avg article words", f"{s['mean_article_words']:.0f}")
k[4].metric("Avg summary words", f"{s['mean_summary_words']:.0f}")
k[5].metric("Compression", f"{s['mean_compression']:.0%}", help="summary words / article words")
st.write("")

t_corpus, t_lead, t_feat, t_kw, t_label = st.tabs(["Corpus", "Lead bias", "Feature distributions", "Keywords", "Labeling & split"])

with t_corpus:
    rows = [dict(category=c, split=sp, documents=n) for c, d in info["split_counts"].items() if c in cats for sp, n in d.items()]
    fig = px.bar(pd.DataFrame(rows), x="category", y="documents", color="split", barmode="stack",
                 color_discrete_map={"train": T.ACCENT, "val": "#8FA6C4", "test": "#CBD5E3"},
                 category_orders={"split": ["train", "val", "test"]}, title="Documents per category and split (document-level split)")
    st.plotly_chart(T.style(fig, 300), width="stretch")
    c1, c2, c3 = st.columns(3)
    for col, field, title in [(c1, "article_words", "Article length (words)"), (c2, "summary_words", "Summary length (words)"),
                              (c3, "compression", "Compression ratio")]:
        f = px.histogram(docs, x=field, nbins=40, title=title, color_discrete_sequence=[T.ACCENT])
        f.update_traces(marker_line_width=0)
        col.plotly_chart(T.style(f, 280, legend=False), width="stretch")
    f = px.box(docs, x="category", y="compression", points=False, color_discrete_sequence=[T.ACCENT], title="Compression by category")
    st.plotly_chart(T.style(f, 280, legend=False), width="stretch")

with t_lead:
    lb = eda["lead_bias"]
    a, r = pd.DataFrame(lb["absolute"]), pd.DataFrame(lb["relative"])
    c1, c2 = st.columns(2)
    f = px.bar(a, x="position", y="rate", title="P(is_summary) by sentence index (first 25)", color_discrete_sequence=[T.ACCENT])
    f.update_yaxes(tickformat=".0%")
    c1.plotly_chart(T.style(f, 320, legend=False), width="stretch")
    r["decile"] = (r["decile"] + 1) * 10
    f = px.bar(r, x="decile", y="rate", title="P(is_summary) by relative position (decile of article)", color_discrete_sequence=[T.ACCENT])
    f.update_yaxes(tickformat=".0%")
    f.update_xaxes(title="% through the article")
    c2.plotly_chart(T.style(f, 320, legend=False), width="stretch")
    first = a.iloc[0]["rate"] if len(a) else 0
    st.caption(f"The first sentence is selected {first:.0%} of the time versus {s['positive_rate']:.0%} overall - "
               "which is why the Lead-N baseline is hard to beat, and why position features are important.")

with t_feat:
    catalog = C.call(C.cached_features_catalog)
    default = [f for f in ["pos_rel", "sim_title", "textrank", "num_density", "tfidf_mean", "len_tokens"] if f in catalog["all_features"]]
    feats = st.multiselect("Features", catalog["all_features"], default=default)
    if st.button("Load feature distributions", help="Builds the train-split feature table on the API (cached afterwards)"):
        st.session_state["feat_req"] = True
    if st.session_state.get("feat_req") and feats:
        fd = C.call(C.cached_feature_dist, tuple(feats), tuple(cats))
        df = pd.DataFrame(fd["values"])
        df["is_summary"] = pd.Series(fd["label"]).map({0: "0 - not in summary", 1: "1 - in summary"})
        cols = st.columns(2)
        for i, f in enumerate(feats):
            lo, hi = df[f].quantile([0.01, 0.99])
            fig = px.histogram(df[(df[f] >= lo) & (df[f] <= hi)], x=f, color="is_summary", barmode="overlay", opacity=0.65,
                               histnorm="probability density", nbins=40, title=f,
                               color_discrete_map={"0 - not in summary": T.MUTED, "1 - in summary": T.ACCENT})
            fig.update_traces(marker_line_width=0)
            cols[i % 2].plotly_chart(T.style(fig, 280), width="stretch")
        st.caption(f"{fd['n_rows']:,} sampled train sentences; 1st-99th percentile shown.")
    else:
        st.info("Pick features and press **Load feature distributions**.")

with t_kw:
    kw = eda["keywords"]
    cols = st.columns(min(len(kw), 3) or 1)
    for i, (c, items) in enumerate(kw.items()):
        d = pd.DataFrame(items).iloc[::-1]
        fig = px.bar(d, x="score", y="term", orientation="h", title=c, color_discrete_sequence=[T.ACCENT])
        fig.update_yaxes(title="")
        fig.update_xaxes(title="class TF-IDF", showticklabels=False)
        cols[i % len(cols)].plotly_chart(T.style(fig, 360, legend=False), width="stretch")

with t_label:
    lab, sp = info["labeling"], info["split"]
    st.markdown(f"""
**Target `is_summary`** - {lab['strategy']}; a pair is accepted when ROUGE-1 F1 >= **{lab['threshold']}**.
Matching is one-to-one, so the number of positives never exceeds the number of reference sentences.
Articles with no aligned sentence ({info['n_dropped']} here) are dropped.

**Split** - {sp['level']}-level, stratified by {sp['stratified_by']}, seed {sp['seed']}, validation {sp['val_size']:.0%} / test {sp['test_size']:.0%}.
Vectorizer, SVD and scaler are fitted on the train split only; the decision threshold is tuned on validation.
""")
    st.caption(f"Source: `{info['source']}` ({info['path']})")
