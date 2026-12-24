"""Model registry and Pipeline assembly for tabular classification and regression."""

from __future__ import annotations

from sklearn.ensemble import (
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import Pipeline

from operational_ai.datasets import TabularTaskSpec
from operational_ai.preprocessing import build_preprocessor


def build_pipelines(
    spec: TabularTaskSpec,
    random_state: int = 42,
) -> dict[str, Pipeline]:
    """Assemble three candidate leak-free Pipelines for ``spec``."""
    if spec.task_type == "classification":
        estimators = {
            "LogisticRegression": LogisticRegression(max_iter=1000),
            "RandomForest": RandomForestClassifier(
                n_estimators=200, random_state=random_state
            ),
            "GradientBoosting": GradientBoostingClassifier(random_state=random_state),
        }
    elif spec.task_type == "regression":
        estimators = {
            "LinearRegression": LinearRegression(),
            "RandomForestRegressor": RandomForestRegressor(
                n_estimators=200, random_state=random_state
            ),
            "GradientBoostingRegressor": GradientBoostingRegressor(
                random_state=random_state
            ),
        }
    else:
        raise ValueError(f"Unsupported task_type: {spec.task_type}")

    step_name = "prep" if spec.categorical_features else "scaler"
    return {
        name: Pipeline([(step_name, build_preprocessor(spec)), ("model", model)])
        for name, model in estimators.items()
    }
