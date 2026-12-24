# Operational AI Projects | Operasyonel Yapay Zeka Projeleri

![CI](https://github.com/EsraHatipoglu/operational-ai-projects/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikit-learn&logoColor=white)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

A production-structured, reproducible tabular ML pipeline suite comparing **9 models** across **2 binary classification** tasks (`restaurant_tipping`, `school_achievement`) and **1 regression** task (`firm_investment`). Includes clean bundled public benchmark datasets, reusable `ColumnTransformer` preprocessing, 5-fold cross-validation, ROC/AUC & feature-importance diagnostics, CLI runner, `.joblib` persistence, unit/integration tests, and GitHub Actions CI.

*Temiz ve açık kaynaklı veri kümelerini içinde barındıran; yeniden kullanılabilir `ColumnTransformer` ön işleme, 5 katlı çapraz doğrulama, ROC/AUC ve özellik önemi grafikleri, CLI arayüzü, testler ve GitHub Actions CI entegrasyonuna sahip uçtan uca tablosal makine öğrenmesi projesi.*

---

## Project Architecture

```text
operational-ai-projects/
├── .github/workflows/ci.yml        # GitHub Actions CI (Python 3.11 & 3.12)
├── pyproject.toml                  # Packaging & `operational-ai` CLI entry point
├── requirements.txt
├── LICENSE                         # MIT License
├── data/                           # Clean public benchmark CSVs (runs out of the box!)
│   ├── README.md                   # Dataset provenance & column schema
│   ├── restaurant_tipping.csv      # 244 × 7 (derived from seaborn `tips`)
│   ├── firm_investment.csv         # 220 × 3 (derived from AER `Grunfeld`)
│   └── school_achievement.csv      # 303 × 9 (derived from statsmodels `STAR98`)
├── src/operational_ai/
│   ├── datasets.py                 # Schema-validated CSV loaders
│   ├── preprocessing.py            # Reusable ColumnTransformer & StandardScaler factory
│   ├── modeling.py                 # Model registry & leak-free Pipeline assembly
│   ├── evaluation.py               # Hold-out + 5-fold CV + ROC/AUC + feature importance
│   ├── visualization.py            # Comparison, CM, ROC, residual & feature charts
│   └── cli.py                      # Command-line runner (`--task`, `--save-models`, ...)
├── tests/test_pipeline.py          # 7 unit & integration tests
└── reports/
    ├── metrics.json                # Machine-readable benchmark output
    ├── metrics_summary.csv         # Tabular summary across all 9 models
    └── figures/                    # Auto-generated diagnostic PNGs
```

---

## Quick Start

```bash
git clone https://github.com/EsraHatipoglu/operational-ai-projects.git
cd operational-ai-projects
pip install -e ".[dev]"

# Run all 3 pipelines, generate metrics & charts, save best models
operational-ai --task all --save-models

# Run a single task via module invocation
PYTHONPATH=src python -m operational_ai --task school

# Run unit & integration tests
pytest -v
```

---

## Benchmark Results (Hold-Out 80/20 + 5-Fold CV)

### 1. Restaurant Tipping Classification (`244 × 7`, mixed numeric + categorical)

| Model | Test Accuracy | Test F1 | Test ROC AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.6735** | **0.6364** | **0.7189** | 0.3748 ± 0.0836 |
| Random Forest | 0.5918 | 0.5000 | 0.5816 | 0.4302 ± 0.0740 |
| Gradient Boosting | 0.5714 | 0.5532 | 0.5859 | **0.4595 ± 0.0588** |

![Tipping Comparison](reports/figures/tipping_comparison.png)
![Tipping Diagnostics](reports/figures/tipping_diagnostics.png)

### 2. Firm Investment Regression (`220 × 3`, continuous)

| Model | Test MAE | Test RMSE | Test R² | 5-Fold CV R² |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest Regressor** | **29.770** | **55.602** | **0.9478** | 0.5698 ± 0.1850 |
| Gradient Boosting Regressor | 34.616 | 63.618 | 0.9316 | 0.4998 ± 0.2743 |
| Linear Regression | 41.890 | 64.082 | 0.9306 | **0.7221 ± 0.0729** |

![Investment Comparison](reports/figures/investment_comparison.png)
![Investment Diagnostics](reports/figures/investment_diagnostics.png)

### 3. School Achievement Classification (`303 × 9`, binary)

| Model | Test Accuracy | Test F1 | Test ROC AUC | 5-Fold CV F1 |
| :--- | :---: | :---: | :---: | :---: |
| **Logistic Regression** | **0.8852** | **0.8679** | **0.9567** | 0.7689 ± 0.0440 |
| **Random Forest** | **0.8852** | **0.8679** | 0.9156 | 0.7906 ± 0.0448 |
| Gradient Boosting | 0.8689 | 0.8462 | 0.9167 | **0.7920 ± 0.0353** |

![School Comparison](reports/figures/school_comparison.png)
![School Diagnostics](reports/figures/school_diagnostics.png)

> **Key engineering insight:** Comparing hold-out scores against 5-fold cross-validation exposes high variance on small datasets (`220–303` rows) — for instance, `RandomForestRegressor` wins the hold-out split on `firm_investment` (`R² = 0.9478`), while `LinearRegression` achieves substantially more stable CV performance (`0.7221 ± 0.0729`).

---

## Türkçe Özet

Bu proje, klasik bir ders ödevinden tam donanımlı ve yeniden üretilebilir bir Python tablosal makine öğrenmesi paketine dönüştürülmüştür:

- **Çalıştırılmaya hazır veri kümeleri:** `data/` klasöründeki açık kaynaklı benchmark CSV dosyaları (`tips`, `Grunfeld`, `STAR98`) sayesinde ek indirme gerekmez; `--data-dir` ile orijinal `O01`/`O02`/`O03` CSV dosyaları da desteklenir.
- **Veri sızıntısı önleme:** Sayısal (`StandardScaler`) ve kategorik (`OneHotEncoder`) dönüşümler `ColumnTransformer` + `Pipeline` içinde kapsüllenmiştir.
- **Kapsamlı değerlendirme:** Hold-out test metriklerine ek olarak 5 katlı çapraz doğrulama, ROC AUC eğrileri, karışıklık matrisi ve özellik önemi grafikleri üretilir.
- **Mühendislik kalitesi:** Paketlenmiş `src/` yapısı, `operational-ai` CLI aracı, 7 otomatik test ve Python 3.11/3.12 GitHub Actions CI iş akışı içerir.

---

## Author

**Esra Hatipoğlu** — [GitHub](https://github.com/EsraHatipoglu) · Licensed under [MIT](LICENSE)
