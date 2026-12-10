"""EDA tab.

Layout = the original single-page EDA (Overview -> Missing values -> Outliers -> Distributions -> Correlation ->
PCA), followed by an "Extra analysis" block with additional tools.

Data comes through the REST API (``/data/summary`` + ``/data/sample``); all analysis is done locally with
pandas / numpy / plotly, so this tab needs no scikit-learn and no other API endpoint.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import ApiClient
from theme import CORRELATION_COLORSCALE
from ui_common import safe

MAX_EDA_ROWS = 20000   # rows fetched for local analysis (the default dataset has exactly 20 000)
MAP_POINTS = 5000


@st.cache_data(show_spinner="Loading dataset via REST API…", ttl=600)
def _load_frame(base_url: str, revision: str, n: int) -> pd.DataFrame:
    """Cached by dataset revision, so a new/uploaded dataset invalidates the cache automatically."""
    return pd.DataFrame(ApiClient(base_url).data_sample(n))


@st.cache_data(show_spinner="Computing PCA…", ttl=600)
def _pca_all(revision: str, _X: pd.DataFrame, max_k: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Standardise + PCA via SVD (same result as sklearn's StandardScaler+PCA). Returns (variance ratios, scores)."""
    X = _X.to_numpy(dtype=float)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - X.mean(axis=0)) / sd
    U, S, _ = np.linalg.svd(Z, full_matrices=False)
    k = min(max_k, len(S))
    return (S ** 2 / np.sum(S ** 2))[:k], (U[:, :k] * S[:k])


def render(api: ApiClient, schema: dict) -> None:
    st.header("Exploratory Data Analysis")
    summ = safe(api.data_summary)
    if summ is None:
        return
    target = schema["target"]
    num_feats = [f["name"] for f in schema["features"] if f["kind"] == "numerical"]
    cat_feats = [f["name"] for f in schema["features"] if f["kind"] == "categorical"]
    bin_feats = [f["name"] for f in schema["features"] if f["kind"] == "binary"]
    revision = str(summ.get("revision", summ["rows"]))
    n = min(summ["rows"], MAX_EDA_ROWS)
    df = safe(_load_frame, api.base_url, revision, n)
    if df is None or df.empty:
        st.warning("Dataset is empty or could not be loaded.")
        return
    if summ["rows"] > n:
        st.info(f"The dataset has {summ['rows']:,} rows; charts below use a random sample of {n:,}.")

    # ------------------------------------------------------------------ Overview
    st.subheader("Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{summ['rows']:,}")
    c2.metric("Columns", len(df.columns))
    c3.metric("Missing cells", int(df.isna().sum().sum()))
    c4.metric("Median price", f"${df[target].median():,.0f}")
    st.dataframe(df.head(20), width="stretch")

    # ------------------------------------------------------------ Missing values
    st.subheader("Missing Values")
    missing = df.isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        st.success("No missing values.")
    else:
        st.plotly_chart(px.bar(x=missing.index, y=missing.values, labels={"x": "Column", "y": "Missing count"},
                               title="Missing values by column"), width="stretch")
        strategy = st.radio(
            "Preview a missing-value handling strategy (display only — "
            "the actual model always imputes via its own Pipeline):",
            ["None (raw)", "Drop rows with any NaN", "Fill numeric with median"], horizontal=True)
        if strategy == "Drop rows with any NaN":
            st.write(f"Rows remaining after drop: {len(df.dropna()):,} / {len(df):,}")
        elif strategy == "Fill numeric with median":
            preview = df.copy()
            num_cols = preview.select_dtypes(include=np.number).columns
            preview[num_cols] = preview[num_cols].fillna(preview[num_cols].median())
            st.write("Preview after median fill:")
            st.dataframe(preview.head(10), width="stretch")

    # ------------------------------------------------------------------ Outliers
    st.subheader("Outlier Detection (IQR method)")
    outlier_col = st.selectbox("Column to inspect", num_feats + [target], index=len(num_feats))
    series = df[outlier_col].dropna()
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    outliers = series[(series < lower) | (series > upper)]
    col1, col2 = st.columns([2, 1])
    with col1:
        st.plotly_chart(px.box(df, y=outlier_col, points="outliers", title=f"Boxplot: {outlier_col}"),
                        width="stretch")
    with col2:
        st.metric("Outliers detected", len(outliers))
        st.metric("Outlier %", f"{100 * len(outliers) / len(series):.2f}%")
        st.caption(f"Bounds: [{lower:,.1f}, {upper:,.1f}]")

    # -------------------------------------------------------------- Distributions
    st.subheader("Distributions")
    dist_col = st.selectbox("Feature distribution", num_feats + [target], index=len(num_feats), key="dist_select")
    log_x = st.checkbox("Log scale (positive values only)", value=False, disabled=bool(df[dist_col].min() <= 0))
    st.plotly_chart(px.histogram(df, x=dist_col, marginal="box", log_x=log_x, title=f"Distribution: {dist_col}"),
                    width="stretch")

    # -------------------------------------------------------------- Correlations
    st.subheader("Correlation Heatmap (top features vs price)")
    corr_cols = [c for c in num_feats if c in df.columns] + [target]
    full_corr = df[corr_cols].corr(numeric_only=True)
    top_n = st.slider("Number of top correlated features to show", 5, min(25, len(corr_cols) - 1), 12)
    price_corr = full_corr[target].drop(target).abs().sort_values(ascending=False)
    display_cols = price_corr.head(top_n).index.tolist() + [target]
    fig = px.imshow(full_corr.loc[display_cols, display_cols], text_auto=".2f", aspect="auto",
                    color_continuous_scale=CORRELATION_COLORSCALE, zmin=-1, zmax=1,
                    title=f"Correlation matrix — top {top_n} features most correlated with price")
    fig.update_layout(height=500)
    st.plotly_chart(fig, width="stretch")
    with st.expander("Show correlation with price for ALL numerical features"):
        ranking = full_corr[target].drop(target).sort_values(key=abs, ascending=False)
        fig_bar = px.bar(x=ranking.values, y=ranking.index, orientation="h",
                         labels={"x": "Correlation with price", "y": "Feature"},
                         title="All features ranked by correlation with price")
        fig_bar.update_layout(yaxis=dict(autorange="reversed"), height=max(400, 20 * len(ranking)))
        st.plotly_chart(fig_bar, width="stretch")

    # ----------------------------------------------------------------------- PCA
    st.subheader("PCA (Principal Component Analysis)")
    k = st.slider("Number of components", 2, min(10, len(corr_cols)), 2)
    pca_df = df[corr_cols].dropna()
    ratios, scores = _pca_all(revision, pca_df.drop(columns=[target]))
    explained = ratios[:k]
    st.write(f"Explained variance (first {k} components): {explained.sum() * 100:.1f}%")
    st.plotly_chart(px.bar(x=[f"PC{i + 1}" for i in range(k)], y=explained,
                           labels={"x": "Component", "y": "Explained variance ratio"},
                           title="PCA explained variance"), width="stretch")
    pca_plot = pd.DataFrame(scores[:, :2], columns=["PC1", "PC2"])
    pca_plot[target] = pca_df[target].to_numpy()

    st.plotly_chart(px.scatter(pca_plot.sample(min(len(pca_plot), 5000), random_state=42),
                            x="PC1", y="PC2", color=target,
                            title="PCA projection (PC1 vs PC2), colored by price",
                            color_continuous_scale="Viridis",
                            render_mode="svg"), width="stretch")

    # =============================================================== Extra analysis
    st.divider()
    st.header("Extra analysis")
    t_market, t_stats, t_cat, t_scatter, t_map = st.tabs(
        ["🏙️ Market view", "📈 Statistics", "🏷️ Categorical", "🔍 Scatter explorer", "🗺️ Map"])

    with t_market:
        st.plotly_chart(px.histogram(df, x=target, nbins=60, title="Price distribution"), width="stretch")
        a, b = st.columns(2)
        a.plotly_chart(px.box(df, x="city", y=target, title="Price by city"), width="stretch")
        b.plotly_chart(px.scatter(df.sample(min(len(df), 5000), random_state=42), x="living_area_sqft", y=target,
                                  color="property_type", opacity=0.5, title="Living area vs price"),
                       width="stretch")

    with t_stats:
        st.caption("Summary statistics of all numerical columns (skew > 1 suggests a long right tail).")
        cols = [c for c in num_feats if c in df.columns] + [target]
        stats = df[cols].describe().T
        stats["skew"] = df[cols].skew()
        stats["missing_%"] = df[cols].isna().mean() * 100
        stats = stats.round(2)
        st.dataframe(stats, width="stretch")
        st.download_button("⬇️ Download statistics (CSV)", stats.to_csv().encode(), "eda_statistics.csv", "text/csv")
        if bin_feats:
            share = (df[bin_feats].mean() * 100).sort_values(ascending=False).round(1)
            st.plotly_chart(px.bar(x=share.values, y=share.index, orientation="h",
                                   labels={"x": "% of properties", "y": "Amenity"}, title="Amenity prevalence")
                            .update_layout(yaxis=dict(autorange="reversed")), width="stretch")

    with t_cat:
        cat = st.selectbox("Categorical feature", cat_feats, index=cat_feats.index("city") if "city" in cat_feats else 0)
        grp = df.groupby(cat)[target].agg(count="count", mean="mean", median="median").sort_values("median")
        order = grp.index.tolist()
        a, b = st.columns(2)
        a.plotly_chart(px.box(df, x=cat, y=target, category_orders={cat: order}, title=f"Price by {cat}"),
                       width="stretch")
        b.plotly_chart(px.bar(grp.reset_index(), x=cat, y="count", category_orders={cat: order},
                              title=f"Number of properties by {cat}"), width="stretch")
        st.dataframe(grp.round(0), width="stretch")

    with t_scatter:
        c1, c2, c3 = st.columns(3)
        x = c1.selectbox("X axis", num_feats, index=num_feats.index("living_area_sqft") if "living_area_sqft" in num_feats else 0)
        y = c2.selectbox("Y axis", num_feats + [target], index=len(num_feats))
        color = c3.selectbox("Color by", ["(none)"] + cat_feats + bin_feats + num_feats + [target])
        sample = df.sample(min(len(df), 5000), random_state=42)
        st.plotly_chart(px.scatter(sample, x=x, y=y, color=None if color == "(none)" else color, opacity=0.5,
                           render_mode="svg",
                           title=f"{y} vs {x} (sample of {len(sample):,})"), width="stretch")
        st.caption(f"Pearson correlation between {x} and {y}: {df[x].corr(df[y]):.3f}")

    with t_map:
        metric = st.radio("Color by", ["price", "price per sqft"], horizontal=True)
        work = df.assign(price_per_sqft=(df[target] / df["living_area_sqft"]).round(0))
        col = target if metric == "price" else "price_per_sqft"
        pts = work.dropna(subset=["latitude", "longitude"]).sample(min(len(work), MAP_POINTS), random_state=42)
        map_fn = getattr(px, "scatter_map", None) or px.scatter_mapbox
        st.plotly_chart(map_fn(pts, lat="latitude", lon="longitude", color=col, hover_name="city",
                       center={"lat": 39.5, "lon": -98.35}, zoom=3, height=520,
                       color_continuous_scale="Viridis", opacity=0.6,
                       **({"map_style": "carto-positron"} if hasattr(px, "scatter_map") else {"mapbox_style": "carto-positron"})),
                width="stretch")
        med = work.groupby("city")[col].median().sort_values(ascending=False)
        st.plotly_chart(px.bar(x=med.index, y=med.values, labels={"x": "City", "y": f"Median {metric}"},
                               title=f"Median {metric} by city"), width="stretch")