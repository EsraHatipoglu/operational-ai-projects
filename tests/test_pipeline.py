"""Unit and integration tests for the Operational AI tabular ML pipeline suite."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from operational_ai.cli import main
from operational_ai.datasets import load_tasks
from operational_ai.evaluation import evaluate_task
from operational_ai.modeling import build_pipelines


class TestOperationalAIPipeline(unittest.TestCase):
    def test_load_all_tasks_have_expected_shapes_and_no_nans(self) -> None:
        tasks = load_tasks("all")
        self.assertEqual([t.key for t in tasks], ["tipping", "investment", "school"])
        expected_shapes = {
            "tipping": (244, 7),
            "investment": (220, 3),
            "school": (303, 9),
        }
        for spec in tasks:
            self.assertEqual(spec.df.shape, expected_shapes[spec.key])
            self.assertEqual(int(spec.df.isna().sum().sum()), 0)

    def test_invalid_task_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            load_tasks("invalid")

    def test_mixed_task_uses_column_transformer(self) -> None:
        tipping = load_tasks("tipping")[0]
        pipes = build_pipelines(tipping)
        self.assertEqual(len(pipes), 3)
        for pipe in pipes.values():
            self.assertIn("prep", pipe.named_steps)
            self.assertIn("model", pipe.named_steps)

    def test_tipping_reproduces_expected_metrics(self) -> None:
        spec = load_tasks("tipping")[0]
        result = evaluate_task(spec, cv_folds=5)
        lr = next(m for m in result.metrics if m["model"] == "LogisticRegression")
        self.assertAlmostEqual(lr["accuracy"], 0.6735, places=4)
        self.assertAlmostEqual(lr["f1"], 0.6364, places=4)
        self.assertIsNotNone(result.roc_data)

    def test_investment_reproduces_expected_metrics(self) -> None:
        spec = load_tasks("investment")[0]
        result = evaluate_task(spec, cv_folds=5)
        rf = next(m for m in result.metrics if m["model"] == "RandomForestRegressor")
        self.assertAlmostEqual(rf["mae"], 29.770, places=3)
        self.assertAlmostEqual(rf["r2"], 0.9478, places=4)

    def test_school_reproduces_expected_metrics(self) -> None:
        spec = load_tasks("school")[0]
        result = evaluate_task(spec, cv_folds=5)
        lr = next(m for m in result.metrics if m["model"] == "LogisticRegression")
        rf = next(m for m in result.metrics if m["model"] == "RandomForest")
        self.assertAlmostEqual(lr["accuracy"], 0.8852, places=4)
        self.assertAlmostEqual(lr["f1"], 0.8679, places=4)
        self.assertAlmostEqual(rf["accuracy"], 0.8852, places=4)
        self.assertAlmostEqual(rf["f1"], 0.8679, places=4)

    def test_cli_saves_metrics_and_joblib_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "reports"
            models_dir = Path(tmp) / "models"
            code = main([
                "--task", "school",
                "--output-dir", str(out_dir),
                "--models-dir", str(models_dir),
                "--no-plots",
                "--save-models",
            ])
            self.assertEqual(code, 0)
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "metrics_summary.csv").exists())
            self.assertTrue(any(models_dir.glob("*.joblib")))


if __name__ == "__main__":
    unittest.main()
