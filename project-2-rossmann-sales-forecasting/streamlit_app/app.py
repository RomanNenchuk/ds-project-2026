"""Streamlit frontend.  Run from the project folder:  streamlit run streamlit_app/app.py"""
from __future__ import annotations

import streamlit as st

import settings
from api_client import ApiClient, ApiError, ApiUnavailable
from views import comparison, eda, forecasting, training

st.set_page_config(page_title="Rossmann sales forecasting", page_icon="📈", layout="wide")


st.markdown(
    """
    <style>
      [data-testid="stMetric"] {background:#F5F6F8; border:1px solid #E5E7EB; border-radius:12px; padding:14px 16px;}
      [data-testid="stMetricLabel"] p {font-size:0.8rem; color:#6B7280;}
      h1 {letter-spacing:-0.02em;}
      .block-container {padding-top:2.2rem;}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient(settings.API_URL, settings.REQUEST_TIMEOUT, settings.TRAIN_TIMEOUT)


PAGES = {
    "1. Data exploration (EDA)": eda,
    "2. Model training": training,
    "3. Model comparison": comparison,
    "4. Forecasting": forecasting,
}

client = get_client()
st.sidebar.title("📈 Rossmann forecasting")
page = st.sidebar.radio("Page", list(PAGES))

try:
    health = client.health()
    st.sidebar.success(f"API online · {len(health['models'])} trained model(s)")
except (ApiUnavailable, ApiError) as exc:
    st.sidebar.error("API offline")
    st.sidebar.caption(str(exc))
st.sidebar.caption(f"API: {settings.API_URL}")

PAGES[page].render(client)
