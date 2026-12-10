"""Shared Plotly look (light, Rossmann-red accent) and a one-line helper to draw figures."""
from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

RED = "#E4002B"
PALETTE = ["#E4002B", "#2563EB", "#F59E0B", "#10B981", "#8B5CF6", "#EC4899", "#06B6D4", "#6B7280"]
SEQUENTIAL = "Reds"
DIVERGING = "RdBu"

_template = go.layout.Template(pio.templates["plotly_white"])
_template.layout.colorway = PALETTE
_template.layout.font = {"family": "Inter, Segoe UI, Arial, sans-serif", "size": 13, "color": "#1F2937"}
_template.layout.title = {"font": {"size": 16}, "x": 0.0, "xanchor": "left"}
_template.layout.paper_bgcolor = "rgba(0,0,0,0)"
_template.layout.plot_bgcolor = "rgba(0,0,0,0)"
_template.layout.margin = {"l": 10, "r": 10, "t": 50, "b": 10}
_template.layout.legend = {"orientation": "h", "yanchor": "bottom", "y": 1.02, "xanchor": "right", "x": 1, "title": {"text": ""}}
pio.templates["rossmann"] = _template
pio.templates.default = "rossmann"


def show(fig: go.Figure, height: int | None = None, **kwargs) -> None:
    """Render a figure with the shared template (theme=None stops Streamlit from overriding the colours)."""
    if height:
        fig.update_layout(height=height)
    st.plotly_chart(fig, use_container_width=True, theme=None, **kwargs)
