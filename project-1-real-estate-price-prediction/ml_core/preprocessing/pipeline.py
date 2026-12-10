"""
Preprocessing pipeline builder.

Builds a scikit-learn ColumnTransformer that:
- imputes missing numerical values (median) and scales them
- imputes missing categorical values (most frequent / constant) and one-hot encodes them
- passes binary (0/1) features through as-is (already numeric, no missing expected,
  but we still guard with a median imputer in case future data has NaNs there)

The resulting ColumnTransformer is meant to be the first step of a full
sklearn Pipeline, with the regressor (RandomForest / XGBoost / LightGBM)
as the second step. Kept separate from the model so training code can
swap models without touching preprocessing.
"""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from ml_core.data_generation.schema import (
    NUMERICAL_FEATURES,
    CATEGORICAL_FEATURES,
    BINARY_FEATURES,
)


def split_selected_features(selected_features: list[str]) -> dict[str, list[str]]:
    """
    Given a list of feature names the user picked in the UI (a subset of
    ALL_FEATURE_NAMES), split them into numerical / categorical / binary
    groups according to the schema. Any name not found in the schema is
    silently ignored (defensive, shouldn't happen if UI is fed from schema).
    """
    numerical = [f for f in selected_features if f in NUMERICAL_FEATURES]
    categorical = [f for f in selected_features if f in CATEGORICAL_FEATURES]
    binary = [f for f in selected_features if f in BINARY_FEATURES]
    return {
        "numerical": numerical,
        "categorical": categorical,
        "binary": binary,
    }


def build_preprocessor(selected_features: list[str]) -> ColumnTransformer:
    """
    Build a ColumnTransformer configured for exactly the given feature set.

    Parameters
    ----------
    selected_features : list[str]
        Feature names chosen by the user for TRAINING (not analytics/prediction-only
        columns). Must be a subset of the schema's ALL_FEATURE_NAMES.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer. Fit it as part of a full Pipeline together
        with the regressor.
    """
    groups = split_selected_features(selected_features)

    transformers = []

    if groups["numerical"]:
        numerical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ])
        transformers.append(("num", numerical_pipeline, groups["numerical"]))

    if groups["categorical"]:
        categorical_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ])
        transformers.append(("cat", categorical_pipeline, groups["categorical"]))

    if groups["binary"]:
        binary_pipeline = Pipeline(steps=[
            ("imputer", SimpleImputer(strategy="median")),
        ])
        transformers.append(("bin", binary_pipeline, groups["binary"]))

    if not transformers:
        raise ValueError(
            "No valid features selected for preprocessing. "
            "Select at least one numerical, categorical, or binary feature."
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return preprocessor


def get_output_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """
    Return the flat list of feature names AFTER transformation (post-OHE),
    in the same order the transformed array's columns appear.
    Requires the preprocessor to already be fitted.
    Used for feature importance plots, where RandomForest gives importances
    per post-OHE column (e.g. 'city_Austin', 'city_Boston', ...).
    """
    return list(preprocessor.get_feature_names_out())
