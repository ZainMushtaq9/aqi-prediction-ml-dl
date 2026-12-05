# Air Quality Index Prediction — Machine Learning + Deep Learning

Predicting hourly Air Quality Index (AQI) from six pollutant measurements across six world cities, comparing linear models, tree ensembles, and a neural network on the same split.

## Headline result

| Model | Test R² | Test RMSE | Test MAE |
|---|---|---|---|
| **RandomForest** | **0.9029** | **7.7036** | **4.5578** |
| MLPRegressor | 0.8875 | 8.2938 | 5.2188 |
| GradientBoosting | 0.8765 | 8.6891 | 5.4380 |
| LinearRegression | 0.7913 | 11.2954 | 8.5041 |
| Ridge | 0.7913 | 11.2953 | 8.5040 |
| Mean baseline | −0.0004 | 24.7285 | 20.5409 |

**Best model: RandomForest — test R² 0.9029, 5-fold CV R² 0.9059 ± 0.0032, MAE 4.5578 AQI points.** This is a regression task, so R² is the headline metric; classification metrics do not apply and none are reported.

## Dataset

`data_Air_Quality.csv` — 52,560 hourly rows from 2023 (1 Jan – 31 Dec), six cities with 8,760 hours each: Brasilia, Cairo, Dubai, London, New York, Sydney. Columns: Date, City, CO, NO2, SO2, O3, PM2.5, PM10, AQI. Zero missing cells, zero duplicate rows; cleaning removed nothing. AQI mean 41.94, range 8.00–188.32. Mean AQI by city: Dubai 79.98, Cairo 58.11, New York 37.27, Sydney 26.17, Brasilia 25.33, London 24.79.

## Approach

- **Features:** log1p transform of all six (right-skewed) pollutants + one-hot city dummies = 11 features.
- **Split:** 80/20 train/test (42,048 / 10,512), `random_state=42`. Linear models and the MLP use standardised features; trees use raw features.
- **Models:** LinearRegression, Ridge, RandomForest (300 trees), GradientBoosting, MLPRegressor (one hidden layer of 100 units) — all scored on the identical split, against a predict-the-mean baseline (R² −0.0004).
- **Validation:** shuffled 5-fold CV of the RandomForest gives R² 0.9059, only 0.003 from the test R². Train R² 0.9873 vs test 0.9029 (gap 0.0844) = mild train-set overfitting, no material generalisation gap.
- **Residuals:** mean −0.0343, std 7.7035; 69.45% of test predictions within 5 AQI points, 86.23% within 10, 97.00% within 20.
- **What drives predictions:** log_PM10 carries 0.7550 of the forest's feature importance; log_O3 is next at 0.0869. Per-city test R² ranges from 0.9514 (Brasilia) to 0.4371 (Cairo).

## Final prediction demo

Three test rows sampled at random (seed 42), forecast with the trained RandomForest. A forecast counts as CORRECT when its absolute error is at most 10 AQI points.

| Sample | Predicted AQI | True AQI | Abs error | Verdict |
|---|---|---|---|---|
| 1 | 17.20 | 21.32 | 4.12 | CORRECT |
| 2 | 72.76 | 72.79 | 0.03 | CORRECT |
| 3 | 26.59 | 26.00 | 0.59 | CORRECT |

**Result: 3/3 CORRECT.**

## Graphs

![AQI distribution](figures/fig_aqi_distribution.png)

![Pollutant distributions](figures/fig_pollutant_distributions.png)

![Correlation matrix](figures/fig_correlation_matrix.png)

![Predicted vs true AQI and residuals](figures/fig_predicted_vs_true_and_residuals.png)

![Feature importances](figures/fig_feature_importances.png)

![Learning curve](figures/fig_learning_curve.png)

## Files

- `42-aqi-prediction-ml-dl-github.ipynb` — the full executed notebook (34 code cells, stored outputs, no errors)
- `REPORT.md` — full write-up: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, reproducibility
- `figures/` — plots extracted from the notebook's stored outputs

## Reproduce

Python 3.12, pandas, NumPy, matplotlib, scikit-learn. Place `data_Air_Quality.csv` next to the notebook (or in `data/` or `input/`) and run it top to bottom — every seed is fixed at 42, so the same numbers come out.
