"""Shared Streamlit helpers: cached API access, page chrome, error handling."""
from __future__ import annotations

import streamlit as st

from client.api_client import ApiClient, ApiError, ApiUnavailable
from ui import theme as T

SYSTEM_LABELS = {"model": "Model (+dedup)", "model_no_dedup": "Model (no dedup)", "lead_n": "Lead-N", "textrank": "TextRank"}
METRICS = [("rouge1", "ROUGE-1"), ("rouge2", "ROUGE-2"), ("rougeL", "ROUGE-L")]


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient()


def header(title: str, subtitle: str = "") -> None:
    st.title(title)
    if subtitle:
        st.markdown(f"<div class='sub'>{subtitle}</div>", unsafe_allow_html=True)


def show_error(exc: ApiError) -> None:
    if isinstance(exc, ApiUnavailable):
        st.error(f"**API unreachable.** {exc.message}. Check that the `api` container is running "
                 "(`docker compose ps`), then retry.")
    elif exc.status == 409 and exc.code == "dataset_unavailable":
        st.warning(f"**Dataset not available.** {exc.message}")
    else:
        st.error(f"**API error {exc.status}.** {exc.message}")


def call(fn, *args, **kwargs):
    """Run an API call; on failure render a friendly message and stop the page."""
    try:
        return fn(*args, **kwargs)
    except ApiError as exc:
        show_error(exc)
        if st.button("Retry", key=f"retry-{fn.__name__}"):
            st.rerun()
        st.stop()


def require_api() -> dict:
    return call(get_client().health)


@st.cache_data(ttl=60, show_spinner=False)
def cached_info() -> dict:
    return get_client().dataset_info()


@st.cache_data(ttl=120, show_spinner="Loading corpus statistics...")
def cached_eda(cats: tuple) -> dict:
    return get_client().eda(list(cats))


@st.cache_data(ttl=300, show_spinner="Computing sentence features (first call fits TF-IDF on the train split)...")
def cached_feature_dist(features: tuple, cats: tuple) -> dict:
    return get_client().feature_distributions(list(features), list(cats))


@st.cache_data(ttl=300, show_spinner=False)
def cached_features_catalog() -> dict:
    return get_client().features()


def demo_banner(info: dict) -> None:
    if info.get("is_demo_data"):
        st.markdown("<div class='banner'><b>Demo data.</b> No BBC News Summary files were found, so a small synthetic "
                    "corpus is used. Put the real dataset into <code>./data</code> and restart the API "
                    "(see README).</div>", unsafe_allow_html=True)


def model_picker(models: list[dict], key: str, label: str = "Model"):
    names = [m["name"] for m in models]
    return st.selectbox(label, names, key=key)


def pct(v, digits: int = 3) -> str:
    return "n/a" if v is None else f"{v:.{digits}f}"
