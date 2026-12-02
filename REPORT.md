# AQI Prediction — Global Air Quality (2023), 6 Cities
## Complete Report
**Notebook:** `aqi-prediction-ml-dl.ipynb` (40 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42 (train/test split, Random Forest, cross-validation folds)
**What changed in this rebuild:** training and results follow the checked baseline — same preprocessing (log1p on the six pollutant columns, standard scaling, one-hot encoding of `City`), same 80/20 split with seed 42, same nine regressors. Only the variable names were renamed consistently throughout the notebook, and 30 EDA cells (EDA 1–30) were added. One adaptation is stated plainly: the baseline also builds deep-learning models, which need a deep-learning framework — this run keeps the baseline's MLP Regressor (a neural net, same settings) and the eight classic regressors, and does not add any framework. The baseline states no headline accuracy or R² figure, so Section 5 reports only the numbers measured here.
**No-markdown rebuild (user rule):** the notebook is 40 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the verified numbers are in Section 5.
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Global Air Quality (2023), 6 cities — 52,560 hourly rows, 9 columns |
| Target | `AQI` (continuous): mean 41.94, median 32.40, range 8.00–188.32 |
| Models | Linear Regression, Ridge, Lasso, Random Forest, Linear SVR, Gradient Boosting, AdaBoost, XGBoost, MLP Regressor (neural net) |
| Split | 80/20, seed 42 → train 42,048, test 10,512 |
| Headline result | **Random Forest test R² 0.9022 (RMSE 7.7331, MAE 4.5710, test n = 10,512)** |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Dataset | Global Air Quality (2023), 6 cities, file `Air_Quality.csv` |
| Local copy in this repo | `data/Air_Quality.csv` (52,560 rows, 3.8 MB) |
| Rows | **52,560** — 8,760 hourly rows per city (one full year each) |
| Columns | **9** — `Date` (hourly timestamps, 2023-01-01 00:00 to 2023-12-31 23:00 UTC), `City` (6 values), 6 pollutant readings (`CO`, `NO2`, `SO2`, `O3`, `PM2.5`, `PM10`), target `AQI` |
| Target | `AQI`: mean **41.94**, std 24.99, median 32.40, min 8.00, max 188.32 |
| Duplicated rows | 0 |
| Literal missing values (NaN) | **0 in every column** |
| Train / test split | 80/20, seed 42 → train **42,048**, test **10,512** (random split, not time-based — see Section 8) |
### Features (7, plus Date and target)
City: `City` — Brasilia, Cairo, Dubai, London, New York, Sydney (8,760 rows each).
Pollutants: `CO` (mean 273.37), `NO2` (28.93), `SO2` (12.05), `O3` (55.30), `PM2.5` (18.62), `PM10` (35.51).
Descriptive statistics (full table: `outputs/tables/dataset_summary.csv`):
| Column | Mean | Std | Min | Median | Max |
|---|---|---|---|---|---|
| CO | 273.37 | 171.58 | 48.00 | 224.00 | 2,145.00 |
| NO2 | 28.93 | 25.47 | 0.00 | 22.10 | 251.90 |
| SO2 | 12.05 | 14.68 | 0.00 | 5.80 | 200.80 |
| O3 | 55.30 | 36.94 | 0.00 | 51.00 | 425.00 |
| PM2.5 | 18.62 | 15.90 | 0.00 | 13.40 | 143.40 |
| PM10 | 35.51 | 41.87 | 0.10 | 20.80 | 550.00 |
| AQI | 41.94 | 24.99 | 8.00 | 32.40 | 188.32 |
---
## 3. EDA summary (30 cells)
All 30 EDA cells are code cells printing `EDA N` first; the full tables and figures are in `outputs/tables/` and `outputs/figures/`.
1. **Shape and dtypes** — 52,560 rows × 9 columns; `Date` datetime, `City` text, 6 pollutant readings and `AQI` numeric.
2. **Head** — first 10 rows; 2023-01-01 00:00 UTC, Brasilia, CO 292.0, AQI 21.16.
3. **Tail** — last 5 rows; 2023-12-31 23:00 UTC.
4. **Describe** — numeric summary; AQI mean 41.94, PM10 mean 35.51 with max 550.00, CO max 2,145.00.
5. **Target distribution** — AQI bands: Good (0–50) 35,085 (66.75%), Moderate (51–100) 15,794 (30.05%), Unhealthy for sensitive groups (101–150) 1,661 (3.16%), Unhealthy (151–200) 20 (0.04%), Very unhealthy (201+) 0.
6. **Missing values** — 0 NaN in every column.
7. **Unique counts** — 0 duplicated rows; `Date` 8,760 unique (one year of hours), `City` 6, `AQI` 20,399 unique, `O3` 301 unique, `PM2.5` 857, `PM10` 1,624, `CO` 1,078, `NO2` 2,297, `SO2` 1,243.
8. **City counts** — exactly 8,760 rows per city: Brasilia, Cairo, Dubai, London, New York, Sydney.
9. **Monthly counts** — January 4,464, February 4,032, March 4,464, April 4,320, May 4,464, June 4,320, July 4,464, August 4,464, September 4,320, October 4,464, November 4,320, December 4,464 — a complete year, no gaps.
10. **Histograms** — all seven numeric columns right-skewed with long upper tails (PM10 to 550, CO to 2,145).
11. **IQR outliers** — PM10 4,648 (8.84%), CO 3,119 (5.93%), NO2 2,369 (4.51%), SO2 2,835 (5.39%), O3 1,183 (2.25%), PM2.5 2,762 (5.25%), AQI 533 (1.01%).
12. **Mean pollutants by city** — Dubai is highest on every pollutant except SO2 (CO 465.89, NO2 57.74, O3 79.06, PM2.5 40.75, PM10 99.48); Cairo leads SO2 (33.36); Sydney is lowest on CO (137.28) and O3 (37.81); Brasilia lowest on NO2 (12.19) and PM2.5 (7.15).
13. **London correlation** — PM10–AQI +0.5879, PM2.5–AQI +0.5709, O3–AQI +0.3283, SO2–AQI +0.2684, CO–AQI +0.2394, NO2–AQI +0.2026.
14. **Brasilia correlation** — O3–AQI +0.8529 dominates; every other pollutant is negative (NO2 −0.3472, SO2 −0.2679, PM2.5 −0.1591, PM10 −0.1586, CO −0.1378): in Brasilia AQI tracks ozone, not particles.
15. **Cairo correlation** — PM2.5–AQI +0.5748, PM10–AQI +0.5633, SO2–AQI +0.1081, CO–AQI +0.0521, NO2–AQI +0.0524, O3–AQI −0.0715.
16. **Dubai correlation** — PM10–AQI +0.8447, PM2.5–AQI +0.6487, O3–AQI +0.3005, SO2–AQI +0.1729, CO–AQI +0.1655, NO2–AQI −0.1415.
17. **New York correlation** — PM10–AQI +0.5607, PM2.5–AQI +0.5569, CO–AQI +0.3205, SO2–AQI +0.2769, O3–AQI +0.2785, NO2–AQI +0.1964.
18. **Sydney correlation** — PM2.5–AQI +0.4187, PM10–AQI +0.4123, SO2–AQI +0.3602, O3–AQI +0.3413, CO–AQI +0.3188, NO2–AQI +0.1791: the weakest particle link of the six cities.
19. **Correlation heatmap** — PM2.5–PM10 +0.8948, CO–NO2 +0.7982, CO–PM2.5 +0.6982, NO2–PM2.5 +0.6065; NO2–O3 −0.2751 is the only sizeable negative pair.
20. **Feature–AQI correlation** — PM10 +0.8330, PM2.5 +0.8174, SO2 +0.5543, CO +0.5210, NO2 +0.4453, O3 +0.4085: particles drive AQI, gases trail.
21. **CO vs AQI** — positive scatter (5,000-row sample, seed 42), correlation +0.5210.
22. **PM2.5 vs AQI** — tight positive scatter (5,000-row sample, seed 42), correlation +0.8174.
23. **PM10 vs AQI** — tightest positive scatter (5,000-row sample, seed 42), correlation +0.8330.
24. **Monthly mean AQI** — September highest (47.33), July 46.29, August 45.74, June 45.18; January lowest (36.84), November 37.90, December 39.78, March 39.44.
25. **AQI bands by city** — Dubai: 415 Good, 6,787 Moderate, 1,558 Unhealthy-sensitive; Cairo: 2,409 Good, 6,228 Moderate, 103 Unhealthy-sensitive, 20 Unhealthy; London: 8,399 Good, 361 Moderate, 0 above 100; Brasilia 8,614 Good; Sydney 8,356 Good; New York 6,892 Good.
26. **AQI by city** — mean AQI: Dubai 79.98, Cairo 58.11, New York 37.27, Sydney 26.17, Brasilia 25.33, London 24.79.
27. **Group means by city** — same ordering as EDA 26; Dubai's PM10 mean (99.48) is ~10× Brasilia's (10.26); Cairo's SO2 mean (33.36) is ~20× Brasilia's (1.68).
28. **AQI KDE by city** — Dubai and Cairo distributions sit clearly right of the other four; London and Brasilia peak near AQI 20.
29. **CO vs PM2.5** — positive scatter (5,000-row sample, seed 42), correlation +0.6982.
30. **Hourly mean AQI** — nearly flat through the day: lowest 08:00 (40.14), highest 17:00 (44.08); the full range is only ~4 AQI points, so hour of day carries almost no signal.
---
## 4. Models
| Item | Detail |
|---|---|
| Cleaning | No missing values, no duplicates; `Date`, `month`, `aqi_band` and `hour` (EDA helper columns) dropped before modelling |
| Preprocessing | log1p on the six pollutant columns, standard scaling, one-hot encoding of `City` (drop first) — same as the baseline |
| Features | `City` + `CO`, `NO2`, `SO2`, `O3`, `PM2.5`, `PM10` (7 features) |
| Target | `AQI` (continuous) |
| Model 1 | Linear Regression |
| Model 2 | Ridge (alpha 0.01) |
| Model 3 | Lasso (alpha 0.01) |
| Model 4 | Random Forest (100 trees, OOB scoring, seed 42) |
| Model 5 | Linear SVR |
| Model 6 | Gradient Boosting (200 trees, learning rate 0.1, max depth 5) |
| Model 7 | AdaBoost (Decision Tree base estimator) |
| Model 8 | XGBoost (200 trees, max depth 5) |
| Model 9 | MLP Regressor — neural net (hidden layers 64, 32; relu; adam; alpha 0.0001; max_iter 100; seed 42) |
---
## 5. Results
**Verified on the held-out test set (n = 10,512): the Random Forest model scores test R² 0.9022, RMSE 7.7331, MAE 4.5710.** It explains 90.22% of AQI variance on unseen hours, with a typical error of 7.73 AQI points. The baseline states no headline accuracy or R² figure, so there is no baseline number to compare against — 0.9022 is the number measured here.
| Model | Test R² | MSE | RMSE | MAE |
|---|---|---|---|---|
| **Random Forest** | **0.9022** | 59.8004 | 7.7331 | 4.5710 |
| AdaBoost | 0.8999 | 61.2106 | 7.8237 | 4.0044 |
| XGBoost | 0.8917 | 66.1826 | 8.1353 | 4.9834 |
| Gradient Boosting | 0.8890 | 67.8647 | 8.2380 | 5.0404 |
| MLP Regressor (neural net) | 0.8841 | 70.8573 | 8.4177 | 5.1776 |
| Linear Regression | 0.8413 | 97.0288 | 9.8503 | 7.0753 |
| Ridge | 0.8413 | 97.0288 | 9.8503 | 7.0753 |
| Lasso | 0.8411 | 97.1017 | 9.8540 | 7.0827 |
| Linear SVR | 0.8255 | 106.6426 | 10.3268 | 6.7752 |
| Mean baseline (predict train mean) | −0.0004 | — | 24.7285 | 20.5409 |
Full table: `outputs/tables/model_comparison.csv`.
Notes: AdaBoost has the lowest MAE (4.0044) despite a lower R² than Random Forest — it makes fewer mid-size errors but more large ones. The three linear models are nearly identical (R² 0.8411–0.8413), so the extra 6 points of R² from the tree ensembles come from non-linear structure the linear models cannot see. The neural net (MLP, R² 0.8841) is beaten by every tree ensemble, so the title's deep-learning angle is not where the accuracy is. Random Forest OOB score: 0.9052. Top Random Forest features: scaled PM10 (0.3919), log1p PM10 (0.3635) — the two PM10 transforms together carry 0.7554 of total importance — then log1p O3 (0.0464). The mean baseline (predict the training mean, 42.04, for every test hour) scores R² −0.0004, RMSE 24.7285, MAE 20.5409: Random Forest cuts the typical error by roughly two-thirds.
Residuals (Random Forest, test set): mean −0.0132, std 7.7331, min −58.98, 25% −2.92, median −0.17, 75% 1.57, max 104.96 — centred on zero with a long positive tail: the worst misses are hours where actual AQI far exceeded the prediction.
---
## 6. Model validation
### 6.1 3-fold cross-validation (training data, shuffled, seed 42)
| Model | CV R² mean | CV R² std | Fold 1 | Fold 2 | Fold 3 |
|---|---|---|---|---|---|
| Random Forest | 0.9005 | 0.0015 | 0.9025 | 0.8987 | 0.9003 |
| XGBoost | 0.8935 | 0.0010 | 0.8948 | 0.8923 | 0.8935 |
| Ridge | 0.8438 | 0.0011 | 0.8448 | 0.8423 | 0.8442 |
| Linear Regression | 0.8438 | 0.0011 | 0.8448 | 0.8423 | 0.8442 |
| Lasso | 0.8437 | 0.0011 | 0.8447 | 0.8422 | 0.8442 |
| Linear SVR | 0.8287 | 0.0015 | 0.8306 | 0.8284 | 0.8270 |
MLP, AdaBoost and Gradient Boosting were skipped from CV because the fits are too slow for CV here; their test metrics stand. CV agrees with the test ranking and the tiny standard deviations (0.0010–0.0015) show the scores are stable, not a lucky split.
### 6.2 Predicted vs actual (Random Forest, test set, n = 10,512)
Points sit close to the diagonal across the full AQI range; the scatter widens above AQI 100, where hours are rare (1,681 of 52,560) and errors grow.
### 6.3 Residuals (Random Forest, test set)
Mean −0.0132, std 7.7331, median −0.17, max +104.96, min −58.98: no systematic bias, but a long positive tail — the model under-predicts the worst pollution hours.
### 6.4 Feature importance (Random Forest)
| Feature | Importance |
|---|---|
| scaled PM10 | 0.3919 |
| log1p PM10 | 0.3635 |
| log1p O3 | 0.0464 |
| scaled O3 | 0.0415 |
| City Cairo | 0.0328 |
PM10 dominates: its two transformed versions together carry 0.7554 of total importance. O3 is next (0.0464 + 0.0415 = 0.0879), then the Cairo city flag (0.0328). Every other pollutant transform sits between 0.011 and 0.015 — full table: `outputs/tables/feature_importance.csv`.
### 6.5 Learning curve (Random Forest, R², 3-fold)
| Training examples | Train R² | Validation R² |
|---|---|---|
| 2,803 | 0.9829 | 0.8709 |
| 9,110 | 0.9843 | 0.8848 |
| 15,417 | 0.9849 | 0.8933 |
| 21,724 | 0.9856 | 0.8977 |
| 28,032 | 0.9861 | 0.9008 |
Validation R² climbs steadily with data (0.8709 → 0.9008) while train R² stays near 0.985 — the model is still gaining from more hours, not saturated. Full table: `outputs/tables/learning_curve.csv`.
---
## 7. Graphs and tables
### Figures — `outputs/figures/` (28 files)
- `eda05_aqi_distribution.png` — AQI distribution with band shading
- `eda08_city_counts.png` — rows per city (8,760 each)
- `eda09_monthly_counts.png` — rows per month
- `eda10_histograms.png` — numeric distributions
- `eda11_boxplots.png` — boxplots with IQR outliers
- `eda12_mean_pollutants_city.png` — mean pollutants by city
- `eda13_london_corr.png` — London correlation heatmap
- `eda14_brasilia_corr.png` — Brasilia correlation heatmap
- `eda15_cairo_corr.png` — Cairo correlation heatmap
- `eda16_dubai_corr.png` — Dubai correlation heatmap
- `eda17_newyork_corr.png` — New York correlation heatmap
- `eda18_sydney_corr.png` — Sydney correlation heatmap
- `eda19_correlation_heatmap.png` — numeric correlation heatmap
- `eda20_feature_aqi_corr.png` — ranked correlation with AQI
- `eda21_co_vs_aqi.png` — CO vs AQI (sample)
- `eda22_pm25_vs_aqi.png` — PM2.5 vs AQI (sample)
- `eda23_pm10_vs_aqi.png` — PM10 vs AQI (sample)
- `eda24_monthly_mean_aqi.png` — monthly mean AQI
- `eda25_aqi_bands_by_city.png` — AQI bands by city
- `eda26_aqi_by_city.png` — mean AQI by city
- `eda28_aqi_kde_by_city.png` — AQI density by city
- `eda29_co_vs_pm25.png` — CO vs PM2.5 (sample)
- `eda30_hourly_mean_aqi.png` — hourly mean AQI
- `predicted_vs_actual.png` — predicted vs actual AQI (Random Forest)
- `residuals.png` — residuals vs predicted AQI (Random Forest)
- `model_comparison.png` — model comparison (test R²)
- `feature_importance.png` — Random Forest feature importance (top 12)
- `learning_curve_rf.png` — learning curve, Random Forest (R²)
### Tables — `outputs/tables/` (20 files)
- `dataset_summary.csv`, `eda01_dtypes.csv`, `target_distribution.csv`, `missing_counts.csv`, `unique_counts.csv`, `outliers_iqr.csv`, `city_counts.csv`, `monthly_counts.csv`, `mean_pollutants_by_city.csv`, `correlation_matrix.csv`, `feature_aqi_corr.csv`, `monthly_mean_aqi.csv`, `aqi_bands_by_city.csv`, `group_means_by_city.csv`, `hourly_mean_aqi.csv`, `model_comparison.csv`, `cv_table.csv`, `residuals_summary.csv`, `feature_importance.csv`, `learning_curve.csv`
### Other files in this folder
- `aqi-prediction-ml-dl.ipynb` — the notebook (40 code cells, 0 markdown cells)
- `data/Air_Quality.csv` — the dataset (52,560 rows)
- `outputs/models/run_summary.txt` — run summary with all headline numbers
---
## 8. Limitations
- The split is random (80/20, seed 42), not time-based: training hours and test hours are interleaved across the same year, so the test score measures interpolation within 2023, not forecasting into a future year. A time-based split would be the honest test for a deployed forecaster.
- The worst pollution hours are the worst predicted: residuals reach +104.96, and only 20 hours in the whole year exceed AQI 150, so the model has almost no examples of severe pollution to learn from.
- The AQI–pollutant link differs by city (Brasilia's AQI tracks O3 at +0.8529 while its particles correlate negatively), but the model uses one shared mapping with a city flag — a per-city model could do better in Brasilia.
- The baseline states no headline figure, so the 0.9022 R² has no baseline number to check against; it is verified here by test set + 3-fold CV, not by matching a stated figure.
- Hour of day carries almost no signal (hourly means 40.14–44.08) and the month pattern is mild (36.84–47.33) — the model is essentially a pollutant-to-AQI mapping, not a time-series model.
- The file is a 2023 snapshot of six cities only; nothing here says anything about other cities, other years, or pollutant mixes outside the observed ranges.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 42-aqi-prediction-ml-dl
# 2. Use the project Python environment (pandas, matplotlib, seaborn, scikit-learn, xgboost, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute aqi-prediction-ml-dl.ipynb --output aqi-prediction-ml-dl.ipynb --ExecutePreprocessor.timeout=1800
```
Runs in about 10 minutes and regenerates `outputs/figures/`, `outputs/tables/` and `outputs/models/run_summary.txt`.
