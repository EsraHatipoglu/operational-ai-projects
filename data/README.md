# Datasets | Veri Kümeleri

All three datasets included in this directory are clean, derived copies of well-known public statistical benchmarks so the entire pipeline runs out of the box with full reproducibility.

| File | Shape | Target | Source Benchmark | Description |
| :--- | :---: | :---: | :--- | :--- |
| `restaurant_tipping.csv` | 244 × 7 | `high_tip` (`0`: 135, `1`: 109) | `seaborn` `tips` | Binary target set to `1` when `tip / total_bill >= 0.16`. Mixed numeric (`total_bill`, `size`) and categorical (`sex`, `smoker`, `day`, `time`) features. |
| `firm_investment.csv` | 220 × 3 | `invest` (continuous) | AER / Rdatasets `Grunfeld` | Corporate gross investment predicted from market `value` and capital stock (`capital`) across 11 firms over 20 years. |
| `school_achievement.csv` | 303 × 9 | `high_achievement` (`0`: 165, `1`: 138) | `statsmodels` `STAR98` | Binary target set to `1` when `PR50M / MATHTOT >= 0.45`. Features: `LOWINC`, `AVYRSEXP`, `AVSALK`, `PERSPENK`, `PTRATIO`, `PCTAF`, `PCTCHRT`, `PCTYRRND`. |
