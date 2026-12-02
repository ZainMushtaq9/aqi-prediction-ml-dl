# AQI Prediction — Global Air Quality (2023), 6 Cities

Regression on hourly air-quality readings from six cities in 2023: predict
the Air Quality Index from pollutant concentrations and city. Nine
regressors compared on a held-out test set.

- **Dataset:** Global Air Quality (2023), 6 cities — 52,560 hourly rows, 9 columns, target `AQI` (continuous, mean 41.94)
- **Notebook:** `aqi-prediction-ml-dl.ipynb` (40 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`

## Verified results (regression, test n = 10,512)

| Model | Test R² | RMSE | MAE |
|---|---|---|---|
| **Random Forest** | **0.9022** | 7.7331 | 4.5710 |
| AdaBoost | 0.8999 | 7.8237 | 4.0044 |
| XGBoost | 0.8917 | 8.1353 | 4.9834 |
| Gradient Boosting | 0.8890 | 8.2380 | 5.0404 |
| MLP Regressor (neural net) | 0.8841 | 8.4177 | 5.1776 |
| Linear Regression | 0.8413 | 9.8503 | 7.0753 |
| Ridge | 0.8413 | 9.8503 | 7.0753 |
| Lasso | 0.8411 | 9.8540 | 7.0827 |
| Linear SVR | 0.8255 | 10.3268 | 6.7752 |

Random Forest explains 90.22% of AQI variance on unseen hours (test
n = 10,512), with a typical error of 7.73 AQI points (RMSE) and 4.57 points
(MAE). 3-fold CV on the training set agrees: R² 0.9005 ± 0.0015. The
mean baseline (predict the training mean for every test hour) scores
R² −0.0004 with RMSE 24.73 — Random Forest cuts the typical error by
roughly two-thirds. The
baseline states no headline accuracy or R² figure, so there is nothing to
compare against — 0.9022 is the verified number measured here. Note the
baseline's title mentions deep learning, but the strongest verified model
here is a tree ensemble, not the neural net (MLP R² 0.8841).

**What the data says:** PM10 (+0.833) and PM2.5 (+0.817) drive AQI; SO2
(+0.554), CO (+0.521), NO2 (+0.445) and O3 (+0.409) matter less. Dubai has
the worst air (mean AQI 79.98, 1,558 hours above 100) and London the
cleanest (24.79). Two-thirds of hours are Good (AQI 0–50, 66.75%), 30.05%
Moderate, 3.16% Unhealthy for sensitive groups, and only 20 hours above
150. AQI peaks in September (47.33) and is lowest in January (36.84); the
hour of day barely matters (40.14 at 08:00 to 44.08 at 17:00).

## Graphs

![AQI distribution](outputs/figures/eda05_aqi_distribution.png)
![Mean AQI by city](outputs/figures/eda26_aqi_by_city.png)
![Correlation heatmap](outputs/figures/eda19_correlation_heatmap.png)
![Predicted vs actual AQI](outputs/figures/predicted_vs_actual.png)
![Residuals](outputs/figures/residuals.png)
![Model comparison](outputs/figures/model_comparison.png)

## What's inside

- `aqi-prediction-ml-dl.ipynb` — clean notebook: 40 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), nine-regressor comparison, 3-fold CV, feature importance, learning curve
- `data/Air_Quality.csv` — dataset (52,560 rows)
- `outputs/figures/` — 28 PNG charts
- `outputs/tables/` — 20 CSV tables (model comparison, CV, residuals, dataset summary, …)

## How to run

```bash
cd 42-aqi-prediction-ml-dl
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
aqi-prediction-ml-dl.ipynb \
--output aqi-prediction-ml-dl.ipynb \
--ExecutePreprocessor.timeout=1800
```

Runs in about 10 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
