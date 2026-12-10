"""PCA for the EDA tab (runs on the API side, where scikit-learn is available)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler


def compute_pca(df: pd.DataFrame, numerical_features: list[str], target: str,
                n_components: int = 2, random_state: int = 42, max_points: int = 5000) -> dict[str, Any]:
    """Standardise numerical features (rows with NaN dropped), fit PCA, return variance + a 2-D projection sample."""
    cols = [c for c in numerical_features if c in df.columns]
    data = df[cols + [target]].dropna()
    if len(data) < 10 or len(cols) < 2:
        raise ValueError("Not enough complete rows / numerical features for PCA.")
    n_components = max(2, min(n_components, len(cols)))
    scaled = StandardScaler().fit_transform(data[cols])
    pca = PCA(n_components=n_components, random_state=random_state)
    comps = pca.fit_transform(scaled)
    idx = np.sort(np.random.default_rng(random_state).choice(len(data), size=min(len(data), max_points), replace=False))
    return {
        "n_rows_used": int(len(data)),
        "explained_variance_ratio": pca.explained_variance_ratio_.astype(float).tolist(),
        "projection": {"PC1": comps[idx, 0].tolist(), "PC2": comps[idx, 1].tolist(),
                       target: data[target].to_numpy()[idx].astype(float).tolist()},
    }
