"""Publication-quality charts for operational tabular ML experiments."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from operational_ai.evaluation import TaskResult

PALETTE = ["#2563EB", "#0EA5E9", "#10B981"]


def _apply_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook", font_scale=1.0)
    plt.rcParams.update({
        "figure.dpi": 140,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
    })


def generate_task_figures(result: TaskResult, figures_dir: Path) -> list[Path]:
    """Generate comparison and diagnostic charts for ``result``."""
    _apply_style()
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    if result.spec.task_type == "classification":
        saved.append(_plot_classification_comparison(result, figures_dir))
        saved.append(_plot_classification_diagnostics(result, figures_dir))
    else:
        saved.append(_plot_regression_comparison(result, figures_dir))
        saved.append(_plot_regression_diagnostics(result, figures_dir))

    return saved


def _plot_classification_comparison(result: TaskResult, figures_dir: Path) -> Path:
    names = [m["model"] for m in result.metrics]
    acc = [m["accuracy"] for m in result.metrics]
    f1 = [m["f1"] for m in result.metrics]
    cv_mean = [m["cv_score_mean"] for m in result.metrics]
    cv_std = [m["cv_score_std"] for m in result.metrics]

    x = np.arange(len(names))
    w = 0.26

    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    b1 = ax.bar(x - w, acc, width=w, label="Test Accuracy", color=PALETTE[0])
    b2 = ax.bar(x, f1, width=w, label="Test F1-Score", color=PALETTE[1])
    b3 = ax.bar(
        x + w,
        cv_mean,
        width=w,
        yerr=cv_std,
        capsize=4,
        label="5-Fold CV F1 (±1 std)",
        color=PALETTE[2],
    )

    for idx, bars in enumerate((b1, b2, b3)):
        for i, bar in enumerate(bars):
            val = bar.get_height()
            offset = (cv_std[i] + 0.012) if idx == 2 else 0.012
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                val + offset,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.8,
            )

    ax.set_xticks(x, names)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title(f"{result.spec.title} — Model Comparison", fontweight="bold", pad=24)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=3, frameon=False, fontsize=8.8)

    out = figures_dir / f"{result.spec.key}_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_classification_diagnostics(result: TaskResult, figures_dir: Path) -> Path:
    assert result.conf_matrix is not None
    n_panels = 3 if result.feature_importances else 2
    fig, axes = plt.subplots(1, n_panels, figsize=(5.4 * n_panels, 4.3))
    fig.subplots_adjust(wspace=0.40)

    sns.heatmap(
        result.conf_matrix,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        xticklabels=["0", "1"],
        yticklabels=["0", "1"],
        linewidths=0.6,
        linecolor="#E2E8F0",
        ax=axes[0],
    )
    axes[0].set_xlabel("Predicted")
    axes[0].set_ylabel("Actual")
    axes[0].set_title(f"Confusion Matrix ({result.best_model_name})", fontweight="bold")

    if result.roc_data is not None:
        fpr, tpr, auc_val = result.roc_data
        axes[1].plot(fpr, tpr, color=PALETTE[0], lw=2.2, label=f"ROC AUC = {auc_val:.3f}")
        axes[1].plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", lw=1.2)
        axes[1].set_xlabel("False Positive Rate")
        axes[1].set_ylabel("True Positive Rate")
        axes[1].set_title("ROC Curve", fontweight="bold")
        axes[1].legend(loc="lower right", frameon=True)

    if result.feature_importances:
        top = result.feature_importances[:8][::-1]
        labels = [k.replace("num__", "").replace("cat__", "") for k, _ in top]
        vals = [v for _, v in top]
        axes[2].barh(labels, vals, color=PALETTE[2])
        axes[2].set_xlabel("Importance / |Coefficient|")
        axes[2].set_title("Top Features", fontweight="bold")

    fig.suptitle(f"{result.spec.title} — Diagnostics", fontweight="bold", y=1.03)
    out = figures_dir / f"{result.spec.key}_diagnostics.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_regression_comparison(result: TaskResult, figures_dir: Path) -> Path:
    names = [m["model"] for m in result.metrics]
    short_map = {
        "LinearRegression": "Linear",
        "RandomForestRegressor": "Random Forest",
        "GradientBoostingRegressor": "Gradient Boost",
    }
    labels = [short_map.get(n, n) for n in names]
    mae = [m["mae"] for m in result.metrics]
    r2 = [m["r2"] for m in result.metrics]
    cv_r2 = [m["cv_score_mean"] for m in result.metrics]

    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.4))
    fig.subplots_adjust(wspace=0.28)
    bars_mae = axes[0].bar(labels, mae, color=PALETTE)
    axes[0].set_title("Test MAE (Lower is Better)", fontweight="bold")
    axes[0].set_ylabel("MAE")
    axes[0].set_ylim(0, max(mae) * 1.18)
    for bar in bars_mae:
        val = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 0.8, f"{val:.2f}", ha="center", fontsize=8.5)

    x = np.arange(len(labels))
    w = 0.35
    b_test = axes[1].bar(x - w / 2, r2, width=w, label="Test R²", color=PALETTE[0])
    b_cv = axes[1].bar(x + w / 2, cv_r2, width=w, label="5-Fold CV R²", color=PALETTE[2])
    axes[1].set_xticks(x, labels)
    axes[1].set_ylim(0, 1.15)
    axes[1].set_title("R² Score (Higher is Better)", fontweight="bold")
    axes[1].set_ylabel("R²")
    axes[1].legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=2, frameon=False, fontsize=8.5)
    for bars in (b_test, b_cv):
        for bar in bars:
            val = bar.get_height()
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 0.015, f"{val:.3f}", ha="center", fontsize=8)

    fig.suptitle(f"{result.spec.title} — Model Comparison", fontweight="bold", y=1.03)
    out = figures_dir / f"{result.spec.key}_comparison.png"
    fig.savefig(out)
    plt.close(fig)
    return out


def _plot_regression_diagnostics(result: TaskResult, figures_dir: Path) -> Path:
    y_true = result.y_test
    y_pred = result.y_pred_best
    residuals = y_true - y_pred

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 4.2))
    axes[0].scatter(y_true, y_pred, alpha=0.8, color=PALETTE[0], edgecolor="white", s=52)
    lims = [min(y_true.min(), y_pred.min()), max(y_true.max(), y_pred.max())]
    axes[0].plot(lims, lims, linestyle="--", color="#EF4444", linewidth=1.4, label="Ideal fit")
    axes[0].set_xlabel("Actual Investment")
    axes[0].set_ylabel("Predicted Investment")
    axes[0].set_title(f"Actual vs. Predicted ({result.best_model_name})", fontweight="bold")
    axes[0].legend(frameon=True)

    axes[1].scatter(y_pred, residuals, alpha=0.8, color=PALETTE[2], edgecolor="white", s=52)
    axes[1].axhline(0, linestyle="--", color="#EF4444", linewidth=1.4)
    axes[1].set_xlabel("Predicted Investment")
    axes[1].set_ylabel("Residual (Actual − Predicted)")
    axes[1].set_title("Residuals Diagnostic", fontweight="bold")

    fig.suptitle(f"{result.spec.title} — Diagnostics", fontweight="bold", y=1.03)
    out = figures_dir / f"{result.spec.key}_diagnostics.png"
    fig.savefig(out)
    plt.close(fig)
    return out
