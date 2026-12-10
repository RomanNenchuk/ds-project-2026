import html

import streamlit as st

from client.api_client import ApiError
from ui import components as C
from ui import theme as T

C.header("Interactive summarization", "Paste text or pick a held-out BBC article; selected sentences are highlighted with their importance scores.")
client = C.get_client()
C.require_api()
info = C.call(C.cached_info)
C.demo_banner(info)
models = C.call(client.list_models)
if not models:
    st.info("No saved models yet - train one on the **Model Training** page first.")
    st.stop()

left, right = st.columns([3, 2], gap="large")
with right:
    model = st.selectbox("Model", [m["name"] for m in models])
    thr = st.slider("FAISS similarity threshold", 0.30, 1.0, float(info["defaults"]["sim_threshold"]), 0.01,
                    help="A candidate is skipped when its cosine similarity to an already selected sentence exceeds this value. 1.0 disables it.")

payload_text = payload_title = reference = None
ref_len = 3
with left:
    mode = st.radio("Input", ["Custom text", "Held-out BBC article"], horizontal=True, label_visibility="collapsed")
    if mode == "Custom text":
        up = st.file_uploader("Upload a .txt file (optional)", type=["txt"])
        default = ("Paste an article here. If the first line is a short headline without a final period, "
                   "it is used as the title.")
        txt = up.getvalue().decode("utf-8", errors="ignore") if up else st.text_area("Text", height=260, placeholder=default)
        payload_text = txt
    else:
        cat = st.selectbox("Category", ["all"] + info["categories"])
        docs = C.call(client.documents, "test", None if cat == "all" else cat, 300)["items"]
        if not docs:
            st.info("No held-out documents for this category.")
            st.stop()
        pick = st.selectbox("Test article", [d["doc_id"] for d in docs],
                            format_func=lambda i: f"{i} - {next(d['title'] for d in docs if d['doc_id'] == i)[:70]}")
        doc = C.call(client.document, pick)
        payload_text, payload_title, reference, ref_len = doc["text"], doc["title"], doc["reference_summary"], doc["reference_length"]
        with st.expander("Reference (human) summary"):
            st.markdown(f"<div class='ref'>{html.escape(reference).replace(chr(10), '<br>')}</div>", unsafe_allow_html=True)
with right:
    n = st.slider("Summary length N (sentences)", 1, 15, min(max(ref_len, 1), 15), key=f"n-{mode}-{ref_len}")
    run = st.button("Summarize", type="primary", disabled=not (payload_text or "").strip())

if run:
    with st.spinner("Scoring sentences..."):
        try:
            st.session_state["sum_res"] = client.summarize(dict(
                model_name=model, text=payload_text, title=payload_title, n_sentences=n, sim_threshold=thr,
                reference_summary=reference))
            st.session_state["sum_ref"] = reference
        except ApiError as exc:
            C.show_error(exc)
            st.session_state.pop("sum_res", None)

res = st.session_state.get("sum_res")
if not res:
    st.stop()

st.divider()
st.subheader("Summary")
st.write(res["summary"])
if res.get("note"):
    st.caption(res["note"])
if res.get("rouge") and st.session_state.get("sum_ref"):
    m = st.columns(3)
    for col, (k, label) in zip(m, C.METRICS):
        col.metric(label, f"{res['rouge'][k]:.3f}")

st.subheader("Source text with sentence importance")
st.markdown("<div class='legend'><span><i style='background:#DCE6F4;box-shadow:inset 3px 0 0 #3D5A80'></i>selected</span>"
            "<span><i style='background:#fff;border:1px solid #B4BDC8'></i>not selected</span>"
            "<span><i style='background:#fff;border:1px dashed #B4BDC8'></i><s>skipped as near-duplicate</s></span>"
            "<span>superscript = model score; hover for rank</span></div>", unsafe_allow_html=True)
parts = []
for s in res["sentences"]:
    tip = f"sentence {s['index'] + 1} | score {s['score']:.3f} | rank {s['rank']}"
    if s["selected"]:
        parts.append(f"<span class='s sel' title='{tip}'>{html.escape(s['text'])}<sup>{s['score']:.2f}</sup></span>")
    elif s["duplicate_of"] is not None:
        tip += f" | cos {s['similarity']:.2f} with sentence {s['duplicate_of'] + 1}"
        parts.append(f"<span class='s dup' title='{tip}'>{html.escape(s['text'])}</span>")
    else:
        alpha = min(max(s["score"], 0), 1) * 0.22
        parts.append(f"<span class='s' style='background:rgba(61,90,128,{alpha:.3f})' title='{tip}'>{html.escape(s['text'])}</span>")
title = f"<span class='ttl'>{html.escape(res['title'])}</span>" if res.get("title") else ""
st.markdown(f"<div class='doc'>{title}{' '.join(parts)}</div>", unsafe_allow_html=True)

with st.expander("Sentence table"):
    import pandas as pd
    df = pd.DataFrame(res["sentences"])
    df["status"] = df.apply(lambda r: "selected" if r.selected else ("duplicate" if pd.notna(r.duplicate_of) else ""), axis=1)
    st.dataframe(df[["index", "score", "rank", "status", "text"]], hide_index=True, width="stretch",
                 column_config={"score": st.column_config.ProgressColumn("score", min_value=0, max_value=1, format="%.3f")})
