"""Training, cross-validation, and hold-out evaluation utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline

from operational_ai.datasets import TabularTaskSpec
from operational_ai.modeling import build_pipelines


@dataclass
class TaskResult:
    """Complete evaluation outcome for one tabular ML task."""

    spec: TabularTaskSpec
    metrics: list[dict[str, Any]]
    best_model_name: str
    best_pipeline: Pipeline
    y_test: np.ndarray
    y_pred_best: np.ndarray
    y_proba_best: np.ndarray | None = None
    conf_matrix: np.ndarray | None = None
    roc_data: tuple[np.ndarray, np.ndarray, float] | None = None
    feature_importances: list[tuple[str, float]] | None = None


def _extract_feature_importances(
    pipeline: Pipeline,
    spec: TabularTaskSpec,
) -> list[tuple[str, float]] | None:
    model = pipeline.named_steps["model"]
    if spec.categorical_features:
        feature_names = list(pipeline.named_steps["prep"].get_feature_names_out())
    else:
        feature_names = list(spec.numeric_features)

    if hasattr(model, "feature_importances_"):
        vals = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        vals = np.abs(np.asarray(model.coef_, dtype=float).ravel())
    else:
        return None

    pairs = sorted(
        zip(feature_names, vals.tolist()),
        key=lambda item: item[1],
        reverse=True,
    )
    return pairs


def evaluate_task(
    spec: TabularTaskSpec,
    test_size: float = 0.2,
    random_state: int = 42,
    cv_folds: int = 5,
) -> TaskResult:
    """Split, cross-validate, fit, and evaluate all models for ``spec``."""
    X, y = spec.X, spec.y
    stratify = y if spec.task_type == "classification" else None

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify
    )

    if spec.task_type == "classification":
        cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scoring = "f1"
    else:
        cv = KFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
        cv_scoring = "r2"

    pipelines = build_pipelines(spec, random_state=random_state)
    rows: list[dict[str, Any]] = []
    fitted: dict[str, tuple[Pipeline, np.ndarray, np.ndarray | None]] = {}

    for name, pipe in pipelines.items():
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring=cv_scoring)
        pipe.fit(X_train, y_train)
        preds = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1] if hasattr(pipe, "predict_proba") and spec.task_type == "classification" else None
        fitted[name] = (pipe, preds, proba)

        if spec.task_type == "classification":
            row: dict[str, Any] = {
                "task": spec.key,
                "task_type": spec.task_type,
                "model": name,
                "accuracy": round(float(accuracy_score(y_test, preds)), 4),
                "f1": round(float(f1_score(y_test, preds)), 4),
                "roc_auc": round(float(roc_auc_score(y_test, proba)), 4) if proba is not None else None,
                "cv_score_mean": round(float(cv_scores.mean()), 4),
                "cv_score_std": round(float(cv_scores.std()), 4),
                "cv_metric": cv_scoring,
            }
            rows.append(row)
        else:
            rows.append({
                "task": spec.key,
                "task_type": spec.task_type,
                "model": name,
                "mae": round(float(mean_absolute_error(y_test, preds)), 3),
                "rmse": round(float(root_mean_squared_error(y_test, preds)), 3),
                "r2": round(float(r2_score(y_test, preds)), 4),
                "cv_score_mean": round(float(cv_scores.mean()), 4),
                "cv_score_std": round(float(cv_scores.std()), 4),
                "cv_metric": cv_scoring,
            })

    sort_key = "f1" if spec.task_type == "classification" else "r2"
    best_row = max(rows, key=lambda r: (r[sort_key], r["cv_score_mean"]))
    best_name = best_row["model"]
    best_pipe, best_preds, best_proba = fitted[best_name]

    cm = None
    roc_data = None
    if spec.task_type == "classification":
        cm = confusion_matrix(y_test, best_preds)
        if best_proba is not None:
            fpr, tpr, _ = roc_curve(y_test, best_proba)
            roc_data = (fpr, tpr, float(roc_auc_score(y_test, best_proba)))

    importances = _extract_feature_importances(best_pipe, spec)

    return TaskResult(
        spec=spec,
        metrics=rows,
        best_model_name=best_name,
        best_pipeline=best_pipe,
        y_test=np.asarray(y_test),
        y_pred_best=np.asarray(best_preds),
        y_proba_best=best_proba,
        conf_matrix=cm,
        roc_data=roc_data,
        feature_importances=importances,
    )
