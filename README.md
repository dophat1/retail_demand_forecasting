# Retail Demand Forecasting

This project forecasts 16 days of product-family sales for 54 Corporación Favorita stores. It starts with transparent seasonal baselines, trains a LightGBM regression model, evaluates it without future-sales leakage, and produces a final test submission.

## Results

Models are compared on the final 16 days of the training data, from 2017-07-31 through 2017-08-15. Predictions are generated recursively: after the first forecast day, lag features use earlier predictions rather than actual holdout sales.

| Model | RMSLE | WMAE |
|---|---:|---:|
| LightGBM | **0.4252** | **0.1600** |
| Seasonal and promotion baseline | 0.5073 | 0.2070 |

LightGBM improves RMSLE by approximately 16.2% over the selected baseline. On this holdout it has a small positive sales bias of approximately 3.8%, indicating slight overall over-forecasting.

![LightGBM and baseline validation metrics](docs/images/model_comparison.png)

*LightGBM improves both the proportional-error objective (RMSLE) and aggregate unit error (WMAE) relative to the selected seasonal baseline.*

These are validation results from one recent time window, not a guarantee of production performance. Rolling backtests and ongoing monitoring are recommended before operational deployment.

## Problem formulation

The raw training table is a dense daily panel indexed by date $t$, store $s$, and product family $f$. Let $y_{t,s,f} \ge 0$ denote the observed unit sales on date $t$, at store $s$, for product family $f$. Evaluation metrics are defined in [Evaluation metrics](#evaluation-metrics).

There are 54 stores and 33 product families, giving 1,782 series per date. The required forecast horizon is 16 days, so the final model estimates:

$$
\hat{y}_{t+h,s,f},
\qquad h \in \{1,2,\ldots,16\}.
$$

The model is trained on the log-transformed target:

$$
z_{t,s,f} = \log\left(1 + y_{t,s,f}\right).
$$

Predictions are returned to the original sales scale and clipped to the nonnegative domain:

$$
\hat{y}_{t,s,f} = \max\left(0,\exp(\hat{z}_{t,s,f})-1\right)
$$

Where:

- $t$: time index
- $s$: store index
- $f$: product family index
- $y$: original sales value
- $z$: log-transformed sales value

This transformation reduces the influence of very large sales values and makes the optimization target more consistent with RMSLE.

The supervised-learning table starts on 2015-08-01. Earlier rows remain available as history for long lags, including the 364-day feature, but are not used as training targets. This limits memory and training time while retaining approximately two recent years of labeled observations.

## Validation protocol and leakage controls

The validation origin is 2017-07-30. The following 16 dates, 2017-07-31 through 2017-08-15, are hidden from the forecasting process and used only for scoring.

A random train/test split would be invalid because it would mix future and past observations from the same time series. This project instead uses fixed-origin recursive validation:

1. Fit feature transformations and the model using targets dated on or before 2017-07-30.
2. Predict 2017-07-31 using only information available at the forecast origin.
3. Append that prediction to the sales history.
4. Build the next day's lag features from historical observations and earlier predictions—not actual validation sales.
5. Repeat until all 16 validation dates have been forecast.

Promotions, calendar fields, holidays, store metadata, and oil prices are treated as known exogenous inputs. Sales-derived variables are always shifted by at least one day. The row-level recursive predictions are saved to `reports/lightgbm_validation_predictions.csv` so the leakage-safe evaluation can be audited separately from training.

### Evaluation metrics

The primary metric is root mean squared logarithmic error (RMSLE). For $N$ validation observations:

$$
\mathrm{RMSLE} = \sqrt{\frac{1}{N}\sum_{i=1}^{N}\left[\log(1+\hat{y}_i)-\log(1+y_i)\right]^2}
$$

Where:

- $N$: total number of validation observations
- $y_i$: actual sales value
- $\hat{y}_i$: predicted sales value

RMSLE emphasizes proportional accuracy and limits domination by the highest-volume families. Lower values are better.

The secondary operational metric is total absolute error normalized by total actual demand. It is labeled WMAE in the project artifacts (it is equivalent to WAPE):

### Weighted Absolute Percentage Error (WAPE)

WAPE measures the total absolute forecast error relative to the total actual sales volume:

$$
\mathrm{WAPE} = \frac{\sum_{i=1}^{N}|\hat{y}_i-y_i|}{\sum_{i=1}^{N}|y_i|}
$$

A lower WAPE indicates better forecasting performance. For example, a WAPE of 20% means that the total absolute forecast error represents 20% of the actual sales volume.

### Signed Forecast Bias

Signed forecast bias measures whether the model systematically overestimates or underestimates demand:

$$
\mathrm{Bias} = \frac{\sum_{i=1}^{N}(\hat{y}_i-y_i)}{\sum_{i=1}^{N}y_i}
$$

Interpretation:

- Positive bias: systematic overforecasting.
- Negative bias: systematic underforecasting.
- Zero bias: no aggregate forecast bias.

Both metrics can be multiplied by 100 to express their values as percentages. They require a nonzero denominator.

Positive bias indicates aggregate over-forecasting and excess-inventory risk; negative bias indicates under-forecasting and stockout risk.

![Actual and predicted daily validation sales](docs/images/daily_actual_vs_predicted.png)

*Daily totals show that the model follows the broad demand pattern but over-forecasts several dates late in the recursive horizon, consistent with the positive aggregate bias.*

![Prediction calibration and log-error distribution](docs/images/calibration_and_errors.png)

*The calibration plot compares row-level predictions with actual sales; the log-error histogram shows the direction and spread of multiplicative forecast errors.*

## Notebook workflow

Run the notebooks in numerical order:

1. [`01_retail_demand_analysis.ipynb`](notebooks/01_retail_demand_analysis.ipynb) explores the data and establishes the seasonal baseline.
2. [`02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) builds the supervised-learning table with calendar, store, promotion, holiday, oil-price, and lagged-sales features.
3. [`03_model_training.ipynb`](notebooks/03_model_training.ipynb) trains LightGBM and performs leakage-safe recursive validation against the baseline.
4. [`04_final_forecast.ipynb`](notebooks/04_final_forecast.ipynb) retrains LightGBM on all labeled observations and creates the final test forecast.
5. [`05_evaluation_visualizations.ipynb`](notebooks/05_evaluation_visualizations.ipynb) examines bias, daily fit, calibration, feature importance, and performance by family and store type.

All notebooks are configured to use the project kernel named `Python (.venv retail_demand_forecasting)`.

## Feature engineering

The model uses 24 predictors. Features are built at the date–store–family level and stored in a fixed column order in `data/ml_feature_metadata.json`.

| Feature group | Columns | Rationale |
|---|---|---|
| Series identity | `store_nbr`, `family_code` | Lets the trees learn different demand levels and behavior by store and family. |
| Current promotion | `onpromotion` | Represents the number of promoted items for the forecast row. |
| Calendar | `day_of_week`, `month`, `day_of_month`, `day_of_year`, `year` | Captures weekly, monthly, annual, and long-term effects. |
| Retail calendar | `is_payday`, `is_national_holiday` | Represents mid-month/month-end pay cycles and national non-work holidays. |
| Store metadata | `cluster`, `city_code`, `state_code`, `type_code` | Captures store format and geographic differences. |
| External signal | `oil_price` | Provides a macroeconomic time-varying input available in the source data. |
| Sales history | `sales_lag_1`, `sales_lag_7`, `sales_lag_14`, `sales_lag_21`, `sales_lag_28`, `sales_lag_364` | Captures immediate momentum, weekly seasonality, and approximate annual recurrence. |
| Promotion history | `promo_lag_7` | Helps distinguish demand changes associated with recent promotional state. |
| Weekly summary | `sales_weekly_mean_4`, `sales_weekly_std_4` | Summarizes level and variability across the previous four matching weekdays. |

Categorical fields are deterministically encoded as integer codes. They are passed to LightGBM as numeric predictors in the current implementation rather than declared as native categorical features. Missing lag rows are removed from the supervised training table; recursive validation and test forecasting always have sufficient history for every configured lag.

## Baseline specification

Notebook 01 evaluates five interpretable forecasts before any machine-learning model is trained:

- Zero forecast as a sanity check
- Seven-day seasonal naive forecast
- Mean of sales at lags 7, 14, 21, and 28
- Four-week seasonal mean adjusted by a shrunk family-level promotion effect
- A blend containing 35% seven-day seasonal demand and 65% promotion-adjusted four-week demand

The promotion effect is estimated from the previous year as the difference between mean promoted and non-promoted log sales for each family. It is shrunk toward zero for small promoted samples and capped to avoid unstable extrapolation. The blended forecast achieved the strongest baseline RMSLE of 0.5073.

## LightGBM specification

The trained estimator is `lightgbm.LGBMRegressor` with a squared-error objective on `log(1 + sales)`.

| Parameter | Value |
|---|---:|
| `objective` | `regression_l2` |
| `n_estimators` | 500 |
| `learning_rate` | 0.05 |
| `num_leaves` | 64 |
| `max_depth` | -1 |
| `min_child_samples` | 100 |
| `subsample` | 0.85 |
| `colsample_bytree` | 0.90 |
| `reg_lambda` | 0.20 |
| `random_state` | 42 |

The validation model is fit only on pre-holdout rows. After the model configuration wins against the baseline, Notebook 04 refits the same specification on every eligible labeled row, including the former holdout, and saves `reports/lightgbm_final_model.txt`.

`subsample=0.85` is recorded in the estimator configuration, but LightGBM's default `subsample_freq=0` leaves row subsampling inactive. Column subsampling remains active through `colsample_bytree=0.90`. Set a positive `subsample_freq` in a future experiment if stochastic row bagging is intended.

No hyperparameter search is performed in the current workflow. The comparison therefore measures a fixed, reproducible model against the baseline rather than reporting the best result from repeated tuning on the same holdout.

![LightGBM split-based feature importance](docs/images/feature_importance.png)

*Split importance indicates that calendar position, recent sales, product family, and the four-week seasonal mean are used frequently by the fitted trees. Importance is diagnostic rather than causal.*

## Recursive inference

The same inference rule is used for validation and test forecasting. In simplified form:

```python
sales_history = observed_sales.copy()

for date in forecast_dates:
    X_date = build_features(
        date=date,
        historical_sales=sales_history,
        known_promotions=promotions,
        store_metadata=stores,
        known_external_data=external_data,
    )
    prediction = np.clip(np.expm1(model.predict(X_date)), 0, None)
    sales_history = append(sales_history, prediction)
```

This procedure accurately represents a 16-step-ahead deployment scenario, but it also allows forecast error to propagate through short lags. That behavior is visible in the daily evaluation charts and should be included in any future backtesting design.

## Project structure

```text
retail_demand_forecasting/
├── data/                 # Source CSVs and generated feature tables (ignored)
├── docs/images/          # Tracked figures embedded in this README
├── notebooks/            # Executed analysis and modeling notebooks
├── reports/              # Models, forecasts, metrics, and figures (ignored)
├── .gitignore
├── README.md
└── requirements.txt
```

Generated data, trained models, figures, submissions, and reports are intentionally excluded from Git.

## Dataset

The project uses the [Kaggle Store Sales - Time Series Forecasting](https://www.kaggle.com/competitions/store-sales-time-series-forecasting) dataset. Place these files directly under `data/`:

```text
data/
├── train.csv
├── test.csv
├── stores.csv
├── holidays_events.csv
├── oil.csv
├── transactions.csv
└── sample_submission.csv
```

The source data is not committed to this repository. Follow the competition's rules and dataset license when downloading or redistributing it.

## Environment setup

The notebooks were run with Python 3.14.5 on Windows using a local `.venv`.

```powershell
# Create the virtual environment
py -3.14 -m venv .venv

# Activate it
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# Register the environment as a Jupyter kernel
python -m ipykernel install --user `
  --name retail-demand-forecasting `
  --display-name "Python (.venv retail_demand_forecasting)"
```

Open the notebooks in VS Code or Jupyter and select `Python (.venv retail_demand_forecasting)` if the kernel is not selected automatically.

## Generated outputs

Running the full workflow creates files under `reports/`, including:

- `submission_lightgbm.csv` — final 28,512-row test forecast
- `lightgbm_final_model.txt` — model retrained on all labeled data
- `ml_baseline_comparison.csv` — baseline and LightGBM validation scores
- `lightgbm_validation_predictions.csv` — row-level holdout predictions
- `evaluation_summary.csv` — RMSLE, WMAE, bias, and mean demand
- Segment-level evaluation tables and diagnostic figures

It also creates `data/ml_training_features.pkl`, the reusable feature table consumed by the model notebooks.

### Artifact lineage

| Producer | Artifact | Consumer |
|---|---|---|
| Notebook 01 | `validation_metrics.csv` | Notebook 03 baseline comparison |
| Notebook 02 | `ml_training_features.pkl` | Notebooks 03 and 04 model fitting |
| Notebook 02 | `ml_feature_metadata.json` | Notebooks 03 and 04 feature ordering and family codes |
| Notebook 03 | `lightgbm_validation_model.txt` | Validation audit and debugging |
| Notebook 03 | `lightgbm_validation_predictions.csv` | Notebook 05 evaluation |
| Notebook 03 | `lightgbm_feature_importance.csv` | Notebook 05 diagnostics |
| Notebook 04 | `lightgbm_final_model.txt` | Final persisted model |
| Notebook 04 | `submission_lightgbm.csv` | Test submission or downstream demand plan |
| Notebook 05 | `evaluation_*.csv` and `evaluation_*.png` | Technical review and monitoring design |

Because `data/*` and `reports/*` are ignored, a fresh clone must recreate these artifacts by running the notebooks in order. The `.gitkeep` files preserve the otherwise empty directories.

## Reproducibility checks

The executed notebooks contain their outputs and use `random_state=42` for LightGBM. The final submission is checked before it is written:

- Exactly 28,512 rows
- One unique prediction per test ID
- No missing or infinite values
- No negative sales forecasts

The expected validation comparison is:

```text
LightGBM RMSLE: 0.425159
LightGBM WMAE:  0.160027
Baseline RMSLE: 0.507331
Baseline WMAE:  0.207011
```

Small numerical differences may occur across LightGBM, compiler, operating-system, or thread-runtime versions. A material difference should trigger checks of feature order, date boundaries, categorical encodings, row sorting, and recursive lag construction.

## Technical limitations

- Validation uses only one 16-day origin. It does not measure variance across seasons, holidays, or disruption periods.
- The model produces point forecasts only. It does not estimate prediction intervals, quantiles, or stockout probabilities.
- Local and regional holidays are not yet mapped to individual stores; only national holidays enter the model.
- Oil prices are forward/backward filled and treated as known external inputs, without explicit publication-lag modeling.
- Store and family codes are numeric labels. Native categorical handling or target-safe encodings may improve generalization.
- Recursive inference exposes the model to its own prediction errors, while supervised training uses observed historical lags. This train/inference mismatch may grow with the forecast horizon.
- Promotions are represented by item counts, but the dataset does not provide discount depth, display placement, or promotion mechanics.
- No systematic hyperparameter tuning, probabilistic calibration, hierarchical reconciliation, or rolling-origin model selection is currently implemented.
- Feature importance is split-based and should not be interpreted as a causal effect. Correlated lag features can divide or distort apparent importance.

![Validation performance by product family and store type](docs/images/segment_performance.png)

*Segment diagnostics reveal substantial variation in accuracy. Difficult product families require more conservative operational treatment than stable segments, even when the overall model score is strong.*

## Using the forecast

The model output represents expected demand, not a finished purchase order. Inventory decisions should also account for:

- Stock already on hand or in transit
- Supplier lead time and case-pack size
- Shelf life and storage capacity
- Desired service level and safety stock
- Different costs for stockouts and excess inventory

Monitor RMSLE, WMAE, signed bias, stockouts, and waste after each forecast cycle. Review difficult or intermittent families more carefully, and retain the seasonal baseline as a transparent fallback if the feature pipeline or model is unavailable.

### Inventory Replenishment

For each store–product family combination, a simplified replenishment quantity can be calculated as:

$$
Q = \max\left(0,\hat{D}_L + SS - I_{\mathrm{onhand}} - I_{\mathrm{inbound}}\right)
$$

Where:

- $Q$: proposed replenishment order quantity
- $L$: supplier lead time in days
- $\hat{D}_L$: cumulative forecast demand during the lead time
- $SS$: safety stock
- $I_{\mathrm{onhand}}$: current available inventory
- $I_{\mathrm{inbound}}$: confirmed inbound inventory expected within the lead time

The cumulative forecast demand is calculated as:

$$
\hat{D}_L = \sum_{h=1}^{L}\hat{y}_{t+h,s,f}
$$

The replenishment logic translates demand forecasts into actionable inventory decisions. Safety stock provides a buffer against demand uncertainty, while existing and incoming inventory are deducted to avoid unnecessary orders.

The maximum function ensures that the proposed order quantity remains nonnegative.

This formulation represents a simplified replenishment policy and does not account for supplier constraints, minimum order quantities, backorders, or inventory holding costs.

The result must then be rounded to supplier case packs and constrained by shelf life, capacity, minimum order quantities, and business approval rules. Safety stock should be derived from an uncertainty estimate and service-level target rather than applying one arbitrary percentage to every series.

In production, log the model version, feature timestamp, forecast creation time, forecast horizon, prediction, actual sales when available, and any human override. This supports drift detection, post-event analysis, and reproducible inventory decisions.
