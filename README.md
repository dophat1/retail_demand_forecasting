# Retail Demand Forecasting

This project forecasts 16 days of product-family sales for 54 Corporación Favorita stores. It starts with transparent seasonal baselines, trains a LightGBM regression model, evaluates it without future-sales leakage, and produces a final test submission.

## Results

Models are compared on the final 16 days of the training data, from 2017-07-31 through 2017-08-15. Predictions are generated recursively: after the first forecast day, lag features use earlier predictions rather than actual holdout sales.

| Model | RMSLE | WMAE |
|---|---:|---:|
| LightGBM | **0.4252** | **0.1600** |
| Seasonal and promotion baseline | 0.5073 | 0.2070 |

LightGBM improves RMSLE by approximately 16.2% over the selected baseline. On this holdout it has a small positive sales bias of approximately 3.8%, indicating slight overall over-forecasting.

These are validation results from one recent time window, not a guarantee of production performance. Rolling backtests and ongoing monitoring are recommended before operational deployment.

## Notebook workflow

Run the notebooks in numerical order:

1. [`01_retail_demand_analysis.ipynb`](notebooks/01_retail_demand_analysis.ipynb) explores the data and establishes the seasonal baseline.
2. [`02_feature_engineering.ipynb`](notebooks/02_feature_engineering.ipynb) builds the supervised-learning table with calendar, store, promotion, holiday, oil-price, and lagged-sales features.
3. [`03_model_training.ipynb`](notebooks/03_model_training.ipynb) trains LightGBM and performs leakage-safe recursive validation against the baseline.
4. [`04_final_forecast.ipynb`](notebooks/04_final_forecast.ipynb) retrains LightGBM on all labeled observations and creates the final test forecast.
5. [`05_evaluation_visualizations.ipynb`](notebooks/05_evaluation_visualizations.ipynb) examines bias, daily fit, calibration, feature importance, and performance by family and store type.

All notebooks are configured to use the project kernel named `Python (.venv retail_demand_forecasting)`.

## Features

The trained model uses 24 predictors, including:

- Sales lags at 1, 7, 14, 21, 28, and 364 days
- Four-week same-weekday sales mean and variability
- Current and lagged promotions
- Day of week, month, day of month, day of year, and payday indicators
- Store number, type, cluster, city, and state
- Product-family encoding
- National holidays and oil prices

The model predicts `log(1 + sales)`, aligning training with RMSLE. Test and validation forecasts are made recursively to prevent actual future sales from entering lag features.

## Project structure

```text
retail_demand_forecasting/
├── data/                 # Source CSVs and generated feature tables (ignored)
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

## Using the forecast

The model output represents expected demand, not a finished purchase order. Inventory decisions should also account for:

- Stock already on hand or in transit
- Supplier lead time and case-pack size
- Shelf life and storage capacity
- Desired service level and safety stock
- Different costs for stockouts and excess inventory

Monitor RMSLE, WMAE, signed bias, stockouts, and waste after each forecast cycle. Review difficult or intermittent families more carefully, and retain the seasonal baseline as a transparent fallback if the feature pipeline or model is unavailable.
