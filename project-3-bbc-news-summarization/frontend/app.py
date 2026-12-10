"""Streamlit entrypoint: navigation + shared chrome. Talks to the ML service over REST only."""
import streamlit as st

st.set_page_config(page_title="BBC Extractive Summarizer", page_icon=":material/article:", layout="wide")

from client.api_client import ApiError  # noqa: E402
from ui import components as C  # noqa: E402
from ui import theme as T  # noqa: E402

T.inject_css()

pages = [
    st.Page("views/eda.py", title="Data Exploration", icon=":material/bar_chart:", default=True, url_path="eda"),
    st.Page("views/training.py", title="Model Training", icon=":material/tune:", url_path="training"),
    st.Page("views/comparison.py", title="Model Comparison", icon=":material/compare_arrows:", url_path="comparison"),
    st.Page("views/summarize.py", title="Interactive Summarization", icon=":material/edit_note:", url_path="summarize"),
]
with st.sidebar:
    st.markdown("### BBC Summarizer")
    st.caption("Extractive summarization as sentence ranking")
    try:
        h = C.get_client().health()
        st.markdown(f"<span class='pill'>API online</span><span class='pill'>{h['n_models']} models</span>",
                    unsafe_allow_html=True)
    except ApiError:
        st.markdown("<span class='pill' style='background:#FBE9E7;color:#8A3B2B'>API offline</span>",
                    unsafe_allow_html=True)
    st.caption(f"Backend: `{C.get_client().base_url}`")
    if st.button("Reload dataset", help="Re-read data files on the API side (cached features are rebuilt)"):
        try:
            C.get_client().reload_dataset()
            st.cache_data.clear()
            st.toast("Dataset reloaded")
        except ApiError as exc:
            C.show_error(exc)
    st.divider()

st.navigation(pages).run()
