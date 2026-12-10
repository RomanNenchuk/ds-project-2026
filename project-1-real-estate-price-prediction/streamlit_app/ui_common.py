"""Small helpers shared by the Streamlit modules."""
from __future__ import annotations

import streamlit as st

from api_client import ApiError


def safe(fn, *args, **kwargs):
    """Call the API; show a friendly error and return None on failure."""
    try:
        return fn(*args, **kwargs)
    except ApiError as e:
        st.error(f"⚠️ {e}")
        return None
