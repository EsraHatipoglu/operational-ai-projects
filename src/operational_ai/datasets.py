"""Dataset loaders for the Operational AI tabular ML pipeline suite."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import pandas as pd

TaskType = Literal["classification", "regression"]

DEFAULT_DATA_DIR = Path(__file__).resolve().parents[2] / "data"


@dataclass(frozen=True)
class TabularTaskSpec:
    """Metadata, feature schema, and data container for a tabular ML task."""

    key: str
    title: str
    task_type: TaskType
    target_column: str
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    df: pd.DataFrame
    source_file: str

    @property
    def X(self) -> pd.DataFrame:
        return self.df.drop(columns=[self.target_column])

    @property
    def y(self) -> pd.Series:
        return self.df[self.target_column]


def _resolve_csv(data_dir: Path, primary_name: str, alt_name: str) -> Path:
    primary = data_dir / primary_name
    if primary.exists():
        return primary
    alt = data_dir / alt_name
    if alt.exists():
        return alt
    raise FileNotFoundError(
        f"Could not find dataset '{primary_name}' (or '{alt_name}') in {data_dir}"
    )


def _load_task(
    key: str,
    title: str,
    task_type: TaskType,
    target_column: str,
    numeric_features: tuple[str, ...],
    categorical_features: tuple[str, ...],
    primary_name: str,
    alt_name: str,
    data_dir: Path | None = None,
) -> TabularTaskSpec:
    root = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    csv_path = _resolve_csv(root, primary_name, alt_name)
    df = pd.read_csv(csv_path)

    required = set(numeric_features) | set(categorical_features) | {target_column}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns {sorted(missing)} in {csv_path}")

    return TabularTaskSpec(
        key=key,
        title=title,
        task_type=task_type,
        target_column=target_column,
        numeric_features=numeric_features,
        categorical_features=categorical_features,
        df=df,
        source_file=csv_path.name,
    )


def load_tasks(
    selection: str = "all",
    data_dir: Path | None = None,
) -> list[TabularTaskSpec]:
    """Load one or all operational tabular ML tasks."""
    builders = {
        "tipping": lambda: _load_task(
            key="tipping",
            title="Restaurant Tipping Classification",
            task_type="classification",
            target_column="high_tip",
            numeric_features=("total_bill", "size"),
            categorical_features=("sex", "smoker", "day", "time"),
            primary_name="restaurant_tipping.csv",
            alt_name="O01_Restoran_Bahsis.csv",
            data_dir=data_dir,
        ),
        "investment": lambda: _load_task(
            key="investment",
            title="Firm Investment Regression",
            task_type="regression",
            target_column="invest",
            numeric_features=("value", "capital"),
            categorical_features=(),
            primary_name="firm_investment.csv",
            alt_name="O02_Firma_Yatirim_Tutari.csv",
            data_dir=data_dir,
        ),
        "school": lambda: _load_task(
            key="school",
            title="School Achievement Classification",
            task_type="classification",
            target_column="high_achievement",
            numeric_features=(
                "LOWINC",
                "AVYRSEXP",
                "AVSALK",
                "PERSPENK",
                "PTRATIO",
                "PCTAF",
                "PCTCHRT",
                "PCTYRRND",
            ),
            categorical_features=(),
            primary_name="school_achievement.csv",
            alt_name="O03_Okul_Basari.csv",
            data_dir=data_dir,
        ),
    }

    if selection == "all":
        return [fn() for fn in builders.values()]
    if selection not in builders:
        raise ValueError(
            f"Unknown task '{selection}'. Choose from: all, {', '.join(builders)}"
        )
    return [builders[selection]()]
