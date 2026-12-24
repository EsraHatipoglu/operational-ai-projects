"""Command-line interface for running the Operational AI tabular ML pipeline suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from operational_ai.datasets import load_tasks
from operational_ai.evaluation import evaluate_task
from operational_ai.visualization import generate_task_figures


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="operational-ai",
        description=(
            "Run leak-free ColumnTransformer ML pipelines on operational tabular datasets."
        ),
    )
    parser.add_argument(
        "--task",
        choices=["all", "tipping", "investment", "school"],
        default="all",
        help="Tabular ML task to execute (default: all).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory with CSV datasets (supports restaurant_tipping.csv or O01_*.csv).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("reports"),
        help="Directory to write metrics and charts (default: reports).",
    )
    parser.add_argument(
        "--cv-folds",
        type=int,
        default=5,
        help="Number of cross-validation folds (default: 5).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip generating PNG evaluation figures.",
    )
    parser.add_argument(
        "--save-models",
        action="store_true",
        help="Persist best fitted Pipeline per task to ./models/<task>.joblib.",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Directory for persisted .joblib pipelines (default: models).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    tasks = load_tasks(args.task, data_dir=args.data_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_metrics: list[dict] = []
    summary_payload: dict = {"cv_folds": args.cv_folds, "tasks": {}}

    for spec in tasks:
        result = evaluate_task(spec, cv_folds=args.cv_folds)
        all_metrics.extend(result.metrics)

        print(f"\n=== {spec.title} ({spec.df.shape[0]} rows x {spec.df.shape[1]} cols) ===")
        print(pd.DataFrame(result.metrics).to_string(index=False))
        print(f"Best model: {result.best_model_name}")

        summary_payload["tasks"][spec.key] = {
            "title": spec.title,
            "task_type": spec.task_type,
            "source_file": spec.source_file,
            "shape": list(spec.df.shape),
            "target": spec.target_column,
            "missing_values": int(spec.df.isna().sum().sum()),
            "best_model": result.best_model_name,
            "models": result.metrics,
        }

        if not args.no_plots:
            figs = generate_task_figures(result, args.output_dir / "figures")
            for fig_path in figs:
                print(f"Saved chart: {fig_path}")

        if args.save_models:
            args.models_dir.mkdir(parents=True, exist_ok=True)
            model_path = args.models_dir / f"{spec.key}_best_{result.best_model_name}.joblib"
            joblib.dump(result.best_pipeline, model_path)
            print(f"Saved model: {model_path}")

    metrics_json = args.output_dir / "metrics.json"
    metrics_csv = args.output_dir / "metrics_summary.csv"
    metrics_json.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    pd.DataFrame(all_metrics).to_csv(metrics_csv, index=False)
    print(f"\nSaved metrics to {metrics_json} and {metrics_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
