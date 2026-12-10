"""Light minimalist look: CSS + Plotly styling."""
import plotly.io as pio
import streamlit as st

ACCENT = "#3D5A80"
MUTED = "#B4BDC8"
INK = "#1F2933"
GRID = "#EEF1F4"
# fixed categorical order (never cycled): slate blue, coral, sage, sand, plum
PALETTE = ["#3D5A80", "#E07A5F", "#6FA287", "#D4A94F", "#8E6C9F"]
BASELINE_COLORS = {"Lead-N": "#B4BDC8", "TextRank": "#7C8794"}

pio.templates.default = "plotly_white"

CSS = """
<style>
  .block-container {padding-top: 2.2rem; padding-bottom: 3rem; max-width: 1200px;}
  h1 {font-weight: 650; letter-spacing: -0.02em; font-size: 1.9rem !important; margin-bottom: .2rem;}
  h2, h3 {font-weight: 600; letter-spacing: -0.01em;}
  [data-testid="stSidebar"] {border-right: 1px solid #E6E9ED;}
  [data-testid="stMetric"] {background: #FFFFFF; border: 1px solid #E6E9ED; border-radius: 10px; padding: .7rem .9rem;}
  [data-testid="stMetricLabel"] p {color: #6B7785; font-size: .78rem;}
  div[data-testid="stExpander"] {border: 1px solid #E6E9ED; border-radius: 10px;}
  .stButton > button, .stFormSubmitButton > button {border-radius: 8px; border: 1px solid #D5DAE0;}
  .stButton > button[kind="primary"], .stFormSubmitButton > button[kind="primary"] {background: #3D5A80; border-color: #3D5A80;}
  .sub {color: #6B7785; margin-top: -.3rem; margin-bottom: 1.2rem;}
  .doc {line-height: 1.85; font-size: 1.0rem; padding: 1.1rem 1.3rem; border: 1px solid #E6E9ED; border-radius: 12px; background: #FFFFFF;}
  .doc .s {padding: 2px 3px; border-radius: 4px; box-decoration-break: clone; -webkit-box-decoration-break: clone;}
  .doc .sel {background: #DCE6F4; box-shadow: inset 3px 0 0 #3D5A80; padding-left: 8px; color: #14202E;}
  .doc .dup {text-decoration: line-through; text-decoration-color: #B4BDC8; color: #8A94A0;}
  .doc sup {font-size: .62rem; color: #3D5A80; margin-left: 3px; font-weight: 600;}
  .doc .ttl {font-weight: 650; font-size: 1.1rem; display: block; margin-bottom: .6rem;}
  .legend span {display: inline-block; margin-right: 1.1rem; font-size: .82rem; color: #6B7785;}
  .legend i {display: inline-block; width: 12px; height: 12px; border-radius: 3px; margin-right: 5px; vertical-align: -1px;}
  .ref {padding: .8rem 1rem; border-left: 3px solid #B4BDC8; background: #F6F7F9; border-radius: 4px; color: #3E4C59;}
  .pill {display:inline-block; padding: 1px 9px; border-radius: 99px; font-size: .74rem; background:#EEF1F4; color:#52606D; margin-right:6px;}
  .banner {padding: .65rem .9rem; border-radius: 8px; background:#FFF8E8; border:1px solid #F0DFB4; color:#6B5720; font-size:.88rem; margin-bottom: 1rem;}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def style(fig, height: int = 340, legend: bool = True):
    fig.update_layout(
        template="plotly_white", height=height, margin=dict(l=8, r=8, t=44, b=8), colorway=PALETTE,
        font=dict(family="Inter, -apple-system, Segoe UI, sans-serif", size=12, color=INK),
        title=dict(font=dict(size=14, color=INK), x=0), showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.0, xanchor="right", x=1, title_text=""),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", hoverlabel=dict(bgcolor="white"))
    fig.update_xaxes(showgrid=False, linecolor="#D5DAE0", zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig
