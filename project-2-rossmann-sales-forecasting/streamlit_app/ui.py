"""Small Streamlit helpers shared by the pages."""
from __future__ import annotations

from typing import Any, Callable

import streamlit as st

from api_client import ApiError, ApiUnavailable


def safe(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
    """Call the API and show a readable error instead of a traceback. Returns None on failure."""
    try:
        return fn(*args, **kwargs)
    except ApiUnavailable as exc:
        st.error(f"🔌 {exc}")
    except ApiError as exc:
        st.error(f"The service returned an error ({exc.status_code}): {exc.detail}")
    return None


def require_models(client) -> list[dict] | None:
    """List trained models; if there are none, explain what to do and return None."""
    models = safe(client.list_models)
    if models is None:
        return None
    if not models:
        st.warning("No trained model yet. Go to the **Model training** page, train a model, then come back.")
        return None
    return models
