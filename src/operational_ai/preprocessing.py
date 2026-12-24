"""Reusable leak-free preprocessing transformers."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from operational_ai.datasets import TabularTaskSpec


def build_preprocessor(spec: TabularTaskSpec) -> ColumnTransformer | StandardScaler:
    """Build a scikit-learn transformer matched to the task's feature schema.

    Mixed numeric + categorical tasks use ``ColumnTransformer`` combining
    ``StandardScaler`` and ``OneHotEncoder(handle_unknown="ignore")``. Purely
    numeric tasks use ``StandardScaler`` directly.
    """
    if spec.categorical_features:
        return ColumnTransformer([
            ("num", StandardScaler(), list(spec.numeric_features)),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                list(spec.categorical_features),
            ),
        ])
    return StandardScaler()
