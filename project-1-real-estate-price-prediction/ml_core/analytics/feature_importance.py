"""
Feature importance utilities: extract, group (post-OHE -> original feature),
and format the model's feature_importances_ for display.
"""

from __future__ import annotations

import pandas as pd

from ml_core.training.trainer import TrainingArtifact
from ml_core.data_generation.schema import CATEGORICAL_FEATURES


def get_feature_importance_df(artifact: TrainingArtifact) -> pd.DataFrame:
    """
    Return a tidy dataframe of [feature, importance] sorted descending,
    using the RAW post-OneHotEncoding feature names (e.g. 'city_Austin').
    Useful for a detailed bar chart.
    """
    if not artifact.feature_importances:
        return pd.DataFrame(columns=["feature", "importance"])

    df = pd.DataFrame(
        list(artifact.feature_importances.items()),
        columns=["feature", "importance"],
    )
    return df.sort_values("importance", ascending=False).reset_index(drop=True)


def get_grouped_feature_importance_df(artifact: TrainingArtifact) -> pd.DataFrame:
    """
    Group one-hot-encoded columns back to their ORIGINAL feature name and
    sum their importances (e.g. all 'city_*' columns collapse into one
    'city' row). This gives a much more interpretable high-level view than
    the raw post-OHE importances, especially for high-cardinality categoricals.
    """
    raw_df = get_feature_importance_df(artifact)
    if raw_df.empty:
        return raw_df

    def original_feature_name(encoded_name: str) -> str:
        # OneHotEncoder output names look like "city_Austin"; numerical/binary
        # pass through unchanged. Match against known categorical originals.
        for cat_feature in CATEGORICAL_FEATURES:
            prefix = f"{cat_feature}_"
            if encoded_name.startswith(prefix):
                return cat_feature
        return encoded_name

    raw_df["original_feature"] = raw_df["feature"].apply(original_feature_name)
    grouped = (
        raw_df.groupby("original_feature")["importance"]
        .sum()
        .reset_index()
        .rename(columns={"original_feature": "feature"})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )
    return grouped
