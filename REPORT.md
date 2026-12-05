# Air Quality Index Prediction with Machine Learning and Deep Learning

## 1. Title

**Air Quality Index Prediction with Machine Learning and Deep Learning**

Predicting hourly Air Quality Index (AQI) from six pollutant measurements across six world cities, comparing linear models, tree ensembles, and a neural network on the same train/test split. Best model: RandomForest, test R² 0.9029.

## 2. Abstract

This project predicts the Air Quality Index (AQI) from hourly pollutant concentrations (CO, NO2, SO2, O3, PM2.5, PM10) recorded in six cities — Brasilia, Cairo, Dubai, London, New York, and Sydney — over the full calendar year 2023 (52,560 hourly rows, 8,760 per city). The data is complete: zero missing cells and zero duplicate rows, so cleaning removed nothing.

Five regression models were trained on the same 80/20 split (42,048 train / 10,512 test, random_state 42) using log-transformed pollutant features plus city identity: LinearRegression, Ridge, RandomForest, GradientBoosting, and an MLP neural network. The headline result is a test R² of **0.9029** from RandomForest (300 trees), with RMSE 7.7036 and MAE 4.5578 AQI points, against a predict-the-mean baseline of R² −0.0004. Shuffled 5-fold cross-validation of the RandomForest gives R² 0.9059 ± 0.0032, only 0.003 away from the test R², so the result generalises. A final demo forecasts AQI for 3 randomly sampled test rows: all 3 predictions land within 10 AQI points of the true value (3/3 CORRECT under the stated tolerance rule). This is a regression task, so the headline metric is R²; classification metrics do not apply and none are reported.

## 3. Gap

Linear models explain only about 79% of the variance in AQI on this data (LinearRegression R² 0.7913, Ridge R² 0.7913), leaving roughly a fifth of the variation unexplained. The pollutant measurements are strongly right-skewed (skew 1.3–3.0) and their relationship with AQI is not linear: PM10 alone correlates 0.8330 with AQI, PM2.5 correlates 0.8174, yet a straight linear fit still misses badly, and city behaviour differs sharply — mean AQI ranges from 24.79 in London to 79.98 in Dubai, and per-city test R² for the best model ranges from 0.9514 (Brasilia) down to 0.4371 (Cairo). The gap this project addresses is therefore concrete and measured, not assumed: can log-transformed pollutant features plus city identity, fed to non-linear learners, close the gap left by linear regression on hourly multi-city AQI data? The answer, measured on a held-out test set, is yes for the tree ensembles — RandomForest lifts test R² from 0.7913 to 0.9029 — while the single-hidden-layer neural network (R² 0.8875) also beats the linear models but does not beat the forest, and it finished training without converging within its 500-iteration limit.

## 4. Innovation

What this notebook does differently from a plain "fit a regressor and report R²" run:

- **Skew-aware features.** All six pollutants are right-skewed (PM10 skew 2.992, SO2 skew 2.638), so every pollutant enters the models as log1p, not raw. City enters as one-hot dummies, giving 11 features in total.
- **A measured baseline first.** Before any model, the notebook scores a predict-the-train-mean baseline (R² −0.0004, RMSE 24.7285, MAE 20.5409), so every model result is judged against a real floor, not against zero.
- **Five models, one split, one table.** Linear, Ridge, RandomForest, GradientBoosting, and an MLP neural network are all scored on the identical 80/20 split and ranked in a single comparison table by test R², RMSE, and MAE.
- **Tolerance-based residual analysis.** Beyond R², the notebook reports the share of test predictions within 5, 10, and 20 AQI points of the truth (69.45%, 86.23%, 97.00%) and uses a 10-point tolerance as the pass rule for the final prediction demo.
- **Per-city breakdown.** Test R² and RMSE are reported separately for each of the six cities, exposing where the model is strong (Brasilia R² 0.9514) and where it is weak (Cairo R² 0.4371) instead of hiding behind a single global number.
- **Feature-importance check.** The forest's importances show log_PM10 alone carries 0.7550 of the total importance, with log_O3 next at 0.0869 — a checkable, quantitative statement about what drives the predictions.

## 5. Methodology

1. **Load and inspect.** Read `data_Air_Quality.csv` (52,560 rows × 9 columns), check dtypes, column list, and the first 10 rows.
2. **Data quality audit.** Count missing values per column (0 everywhere), count exact duplicate rows (0), and summarise AQI and each pollutant (mean, std, min, quartiles, max, skew, zero counts).
3. **Clean.** Drop exact duplicates and drop rows with missing values. Nothing was removed: 52,560 rows before and after cleaning, 0 missing and 0 duplicates remaining.
4. **Explore.** AQI by city, by month, and by hour of day; pollutant distributions; Pearson correlation of each pollutant with AQI; correlation heatmap.
5. **Feature engineering.** `log1p` transform of CO, NO2, SO2, O3, PM2.5, PM10 (all right-skewed). One-hot encode `City` with `drop_first=True`. Target is AQI. Feature matrix: 52,560 × 11.
6. **Split.** 80/20 train/test split, `random_state=42`. Train 42,048 rows (mean AQI 42.04), test 10,512 rows (mean AQI 41.54). Features are standardised with `StandardScaler` (fit on train only) for the linear models and the MLP; the tree models use the unscaled features.
7. **Baseline.** Predict the train mean for every test row: R² −0.0004, RMSE 24.7285, MAE 20.5409.
8. **Train five models** on the same split: LinearRegression; Ridge (alpha 1.0); RandomForestRegressor (300 trees, random_state 42); GradientBoostingRegressor (random_state 42); MLPRegressor (one hidden layer of 100 units, max_iter 500, random_state 42).
9. **Compare.** Rank all five by test R², RMSE, and MAE in one table.
10. **Validate the winner.** Shuffled 5-fold cross-validation of RandomForest (100 trees per fold, R² scoring); residual analysis (mean, std, min/max, share within 5/10/20 AQI points); learning curve (3-fold, 50 trees); train vs test R² gap; per-city test R² and RMSE.
11. **Final demo.** Sample 3 test rows at random (seed 42) and forecast their AQI with the trained RandomForest; a forecast counts as CORRECT when its absolute error is at most 10 AQI points.

Tools: Python 3.12, pandas, NumPy, matplotlib, scikit-learn.

## 6. Dataset

File: `data_Air_Quality.csv` (in this project folder). Hourly air-quality records for six cities over the full year 2023.

| Item | Value |
|---|---|
| Rows | 52,560 |
| Columns | 9: Date, City, CO, NO2, SO2, O3, PM2.5, PM10, AQI |
| Date range | 2023-01-01 00:00 to 2023-12-31 23:00 (hourly) |
| Cities | Brasilia, Cairo, Dubai, London, New York, Sydney — 8,760 rows each |
| Missing cells | 0 (all columns, 0.0%) |
| Exact duplicate rows | 0 (0.0%) |
| Rows removed by cleaning | 0 (52,560 before, 52,560 after) |
| AQI mean / std / median | 41.94 / 24.99 / 32.40 |
| AQI min / max | 8.00 / 188.32 |

AQI bands in the data (US EPA band edges): Good (≤50): 35,085 rows; Moderate (51–100): 15,794; Unhealthy for Sensitive Groups (101–150): 1,661; Unhealthy (151–200): 20; Very Unhealthy: 0; Hazardous: 0. Two-thirds of all hours are "Good" and no hour reaches "Very Unhealthy" — the target is concentrated at low AQI values with a long tail up to 188.32.

Mean AQI by city: Dubai 79.98, Cairo 58.11, New York 37.27, Sydney 26.17, Brasilia 25.33, London 24.79. Mean AQI by month peaks in September (47.33) and is lowest in January (36.84). Mean AQI by hour is flat (40.14–44.08), peaking at 17:00 (44.08) — hour of day carries almost no signal, so month and hour were inspected but not used as features.

Pollutant summary (all 52,560 rows):

| Pollutant | Mean | Std | Min | Max | Skew | Zeros |
|---|---|---|---|---|---|---|
| CO | 273.373 | 171.579 | 48.0 | 2145.0 | 1.879 | 0 |
| NO2 | 28.931 | 25.474 | 0.0 | 251.9 | 2.010 | 60 |
| SO2 | 12.052 | 14.684 | 0.0 | 200.8 | 2.638 | 2 |
| O3 | 55.304 | 36.940 | 0.0 | 425.0 | 1.300 | 899 |
| PM2.5 | 18.622 | 15.897 | 0.0 | 143.4 | 1.762 | 3 |
| PM10 | 35.506 | 41.867 | 0.1 | 550.0 | 2.992 | 0 |

Correlation with AQI: PM10 0.8330, PM2.5 0.8174, SO2 0.5543, CO 0.5210, NO2 0.4453, O3 0.4085. Particulate matter dominates the linear association with AQI.

## 7. Results

### Model comparison (test set, n = 10,512)

| Model | Test R² | Test RMSE | Test MAE |
|---|---|---|---|
| **RandomForest** | **0.9029** | **7.7036** | **4.5578** |
| MLPRegressor | 0.8875 | 8.2938 | 5.2188 |
| GradientBoosting | 0.8765 | 8.6891 | 5.4380 |
| LinearRegression | 0.7913 | 11.2954 | 8.5041 |
| Ridge | 0.7913 | 11.2953 | 8.5040 |
| Mean baseline | −0.0004 | 24.7285 | 20.5409 |

RandomForest is the best model on all three metrics. It explains 90.29% of the variance in held-out AQI, beats the linear models by 0.1116 R², and cuts the baseline RMSE from 24.7285 to 7.7036. The MLP (one hidden layer of 100 units) finished its 500 iterations without converging — scikit-learn raised a ConvergenceWarning — so its R² 0.8875 is the result as trained, not a fully converged network. Ridge and LinearRegression are effectively identical (R² 0.7913 both).

### Residual analysis (RandomForest, test set)

| Metric | Value |
|---|---|
| Residual mean | −0.0343 |
| Residual std | 7.7035 |
| Residual min / max | −60.03 / 106.73 |
| Within 5 AQI points | 69.45% |
| Within 10 AQI points | 86.23% |
| Within 20 AQI points | 97.00% |

Residuals are centred on zero (mean −0.0343, no systematic bias), but the tails are wide: the worst over-prediction misses by 106.73 points and the worst under-prediction by 60.03 points, so rare extreme hours are still mispredicted even though 97.00% of forecasts land within 20 points.

### Per-city test performance (RandomForest)

| City | n (test) | Test R² | Test RMSE |
|---|---|---|---|
| Brasilia | 1,782 | 0.9514 | 2.01 |
| Dubai | 1,722 | 0.8453 | 8.19 |
| London | 1,820 | 0.7432 | 4.90 |
| New York | 1,707 | 0.5949 | 9.95 |
| Sydney | 1,746 | 0.5824 | 6.45 |
| Cairo | 1,735 | 0.4371 | 11.15 |

The global R² 0.9029 hides large city differences: the model is excellent in Brasilia and Dubai but weak in Cairo (R² 0.4371, RMSE 11.15), the city with the second-highest mean AQI and the widest AQI range (25.45–188.32).

### Feature importances (RandomForest)

| Feature | Importance |
|---|---|
| log_PM10 | 0.7550 |
| log_O3 | 0.0869 |
| City_Cairo | 0.0341 |
| log_PM2.5 | 0.0292 |
| log_SO2 | 0.0261 |
| log_NO2 | 0.0245 |
| log_CO | 0.0224 |
| City_New York | 0.0085 |
| City_Sydney | 0.0071 |
| City_Dubai | 0.0053 |
| City_London | 0.0008 |

log_PM10 alone carries 75.50% of the forest's importance — consistent with PM10 having the highest correlation with AQI (0.8330). Note this is importance within the fitted forest, not a causal claim: PM10 and PM2.5 are themselves strongly correlated, so the forest leans on one of them.

### Graphs

AQI distribution (right-skewed, most hours "Good", tail to 188.32):

![AQI distribution](figures/fig_aqi_distribution.png)

Pollutant distributions (all six right-skewed — the reason for the log1p transform):

![Pollutant distributions](figures/fig_pollutant_distributions.png)

Correlation matrix of pollutants and AQI:

![Correlation matrix](figures/fig_correlation_matrix.png)

Predicted vs true AQI and residual distribution (RandomForest, test set):

![Predicted vs true AQI and residuals](figures/fig_predicted_vs_true_and_residuals.png)

RandomForest top-10 feature importances:

![Feature importances](figures/fig_feature_importances.png)

Learning curve (RandomForest, 50 trees, 3-fold):

![Learning curve](figures/fig_learning_curve.png)

## 8. Validation

**Cross-validation.** Shuffled 5-fold cross-validation of the RandomForest (100 trees per fold, R² scoring) gives fold scores [0.9028, 0.9015, 0.9098, 0.9081, 0.9073], mean R² **0.9059**, std 0.0032. The CV–test gap is |0.9059 − 0.9029| = **0.003** — the held-out test result is fully consistent with cross-validation, and the tiny std (0.0032) shows the score is stable across folds.

**Train/test gap and over/underfit verdict.** Train R² 0.9873 vs test R² 0.9029 — a gap of **0.0844**. The 300-tree forest memorises part of the training data (train R² near 0.99 is expected for an unpruned forest on 42,048 rows), so there is **mild overfitting on the training set**. It does not turn into a generalisation failure: the shuffled 5-fold CV mean (0.9059) matches the test R² (0.9029) to within 0.003, and the model beats the linear models by 0.1116 R² and the mean baseline by about 0.903 R², so it is **not underfit** either. Verdict: mild train-set overfitting, no material generalisation gap, not underfit.

**Learning-curve caveat.** The learning curve (3-fold, 50 trees) reports train R² [0.9887, 0.9864, 0.9831, 0.9840] at training sizes [7,008, 16,352, 25,696, 35,040] but validation R² [−0.0202, 0.4956, 0.3392, 0.4270]. Those validation numbers are far below the shuffled 5-fold CV (0.9059) because the learning curve uses unshuffled folds on data ordered by city and date, so each validation fold is a contiguous block unlike the training folds. The learning-curve validation scores are therefore not comparable to the shuffled CV and are reported here as-is, not used for the verdict; the reliable generalisation estimate is the shuffled 5-fold CV above.

**What validation does not cover.** The split is random, not time-based: test rows are interleaved with training rows across the year, so the reported R² measures interpolation within 2023, not forecasting future hours. The per-city table shows the model is weakest exactly where AQI is highest and most variable (Cairo), and the residual tails (min −60.03, max 106.73) show extreme hours are poorly predicted.

## 9. Final Prediction Demo + Verdict

The last notebook cell samples 3 test rows at random (seed 42) and forecasts their AQI with the trained RandomForest.

**Tolerance rule (from the notebook code):** a forecast counts as CORRECT when its absolute error is at most **10 AQI points** (`err <= 10`); otherwise WRONG.

| Sample | Predicted AQI | True AQI | Abs error | Verdict |
|---|---|---|---|---|
| 1 | 17.20 | 21.32 | 4.12 | CORRECT |
| 2 | 72.76 | 72.79 | 0.03 | CORRECT |
| 3 | 26.59 | 26.00 | 0.59 | CORRECT |

**Result: 3/3 CORRECT.** All three sampled forecasts fall inside the 10-point tolerance, including sample 2, which misses by only 0.03 AQI points. This is consistent with the full test set, where 86.23% of predictions land within 10 AQI points. The demo is a 3-row illustration of the trained model, not a separate evaluation — the real evidence is the test R² 0.9029 and the 5-fold CV R² 0.9059.

**Verdict: PASS.** The RandomForest predicts AQI with test R² 0.9029, CV R² 0.9059, MAE 4.5578, and 3/3 sampled forecasts inside tolerance. Limitations to carry forward: mild train-set overfitting (gap 0.0844), weak performance in Cairo (R² 0.4371), wide residual tails on extreme hours, and no time-based (future-hour) validation yet.

## 10. Future Plan

1. **Time-based validation.** Replace the random split with a forward-in-time split (e.g. train on Jan–Sep, test on Oct–Dec) to measure true forecasting skill on future hours.
2. **Fix the Cairo weakness.** Investigate why Cairo (R² 0.4371) lags Brasilia (0.9514) — check SO2, which averages 33.36 in Cairo vs 1.68 in Brasilia, and whether city-specific models or interaction features help.
3. **Tune the forest.** Grid-search `max_depth`, `min_samples_leaf`, and `n_estimators` to close the 0.0844 train–test gap, and compare a tuned forest against the tuned MLP.
4. **Converge the MLP.** Raise `max_iter`, add early stopping, and scale features consistently, then re-score — the current MLP result carries an unconverged-training warning.
5. **Add time features.** Month and hour were inspected but not used; add them (plus lagged AQI and rolling pollutant means) and test whether they lift the weak cities.
6. **Extreme-hour handling.** The residual tails (−60.03 to 106.73) show rare high-AQI hours are missed; test a model trained with sample weighting on high-AQI hours or a separate high-AQI classifier.
7. **More cities and years.** Extend beyond the six cities and single year 2023 to test whether the model transfers to new locations.

## 11. References

- scikit-learn documentation — RandomForestRegressor, GradientBoostingRegressor, MLPRegressor, LinearRegression, Ridge, cross_val_score, learning_curve, train_test_split, StandardScaler, r2_score, mean_squared_error, mean_absolute_error.
- pandas documentation — data loading, grouping, and descriptive statistics.
- matplotlib documentation — histograms, correlation heatmap, scatter and residual plots, learning curve.
- NumPy documentation — log1p transform and numerical operations.
- US EPA Air Quality Index categories — band edges used for the AQI breakdown (Good ≤50, Moderate 51–100, Unhealthy for Sensitive Groups 101–150, Unhealthy 151–200, Very Unhealthy 201–300, Hazardous 301+).
- Dataset file: `data_Air_Quality.csv` — hourly pollutant and AQI records, 2023, six cities (see Section 6).

## 12. Reproducibility

- **Notebook:** `42-aqi-prediction-ml-dl-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, 0 error outputs, fully executed top to bottom (execution counts 1–34). The last cell is the 3-sample prediction demo; its stored output shows 3/3 CORRECT.
- **Data:** place `data_Air_Quality.csv` next to the notebook (or in a `data/` or `input/` subfolder). The first cell looks for `Air_Quality.csv` in the working folder, then `data/`, then `input/`, and loads it with `parse_dates=["Date"]`.
- **Environment:** Python 3.12 with pandas, NumPy, matplotlib, scikit-learn.
- **Seeds and splits:** `random_state=42` everywhere — the 80/20 split, the RandomForest, GradientBoosting, MLP, the shuffled 5-fold CV, and the 3-row demo sample. Re-running the notebook end to end reproduces the same split, the same models, and the same numbers.
- **Results file:** `results_summary.csv` in the project folder records test R² and CV score per model (RandomForest R² 0.9029, CV 0.9059; MLPRegressor R² 0.8875; GradientBoosting R² 0.8765; LinearRegression R² 0.7913; Ridge R² 0.7913). The classification-metric columns in that file are empty because this is a regression task.
- **Figures:** the six PNGs in `figures/` are extracted from the notebook's own stored plot outputs, not re-drawn.
