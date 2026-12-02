# Retail Demand Forecasting

This project explores historical retail sales data and builds models to forecast future product demand.

## Project structure

```text
retail_demand_forecasting/
├── data/       # Local raw and processed datasets (not committed)
├── notebooks/  # Exploration and experiments
├── reports/    # Generated figures and analysis
└── src/        # Reusable data and modelling code
```

## Setup

The project uses a local Python virtual environment named `.venv`.

```powershell
# Activate the environment on Windows
.\.venv\Scripts\Activate.ps1

# Upgrade pip
python -m pip install --upgrade pip
```

Install project dependencies once a `requirements.txt` file is available:

```powershell
python -m pip install -r requirements.txt
```

## Dataset

Place downloaded source data under `data/raw/`. Dataset files are intentionally excluded from Git because they may be large or have redistribution restrictions.

When the dataset source is confirmed, document its name, download URL, license, and expected filenames here so the setup remains reproducible.

## Workflow

1. Store the original data in `data/raw/`.
2. Use notebooks for exploration and prototyping.
3. Move reusable preprocessing, training, and evaluation logic into `src/`.
4. Save generated tables and figures in `reports/`.

