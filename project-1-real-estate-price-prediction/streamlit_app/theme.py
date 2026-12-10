"""
Shared Plotly theming (ported from the original app): a light, readable default so charts don't render
with the dark/red defaults. Call apply_theme() once at app startup.
"""

import plotly.express as px
import plotly.io as pio
import plotly.graph_objects as go

# A soft, light custom template layered on top of "plotly_white"
_LIGHT_TEMPLATE = go.layout.Template(
    layout=go.Layout(
        font=dict(family="sans-serif", size=13, color="#1A1A1A"),
        paper_bgcolor="white",
        plot_bgcolor="white",
        colorway=[
            "#2E7D6B", "#4C72B0", "#DD8452", "#8172B2",
            "#55A868", "#C44E52", "#937860", "#DA8BC3",
        ],
        xaxis=dict(gridcolor="#EAEAEA", zerolinecolor="#DDDDDD"),
        yaxis=dict(gridcolor="#EAEAEA", zerolinecolor="#DDDDDD"),
    )
)

# Diverging colorscale for correlation heatmaps: readable on a white background,
# without the harsh dark-red-on-black look of the raw RdBu_r default.
CORRELATION_COLORSCALE = "RdBu"

# Sequential colorscale used for PCA / density-style plots
SEQUENTIAL_COLORSCALE = "Teal"

# Neutral accent used for reference/diagonal lines (perfect-prediction line,
# zero-residual line) instead of pure red
REFERENCE_LINE_COLOR = "#B0413E"


def apply_theme():
    """Register and activate the light template as the global Plotly default."""
    pio.templates["real_estate_light"] = _LIGHT_TEMPLATE
    pio.templates.default = "plotly_white+real_estate_light"
    px.defaults.template = "plotly_white+real_estate_light"
    px.defaults.color_continuous_scale = SEQUENTIAL_COLORSCALE
