# London City Bike Demand Forecasting

Predicting bike hire and return demand in the London City Bike system using time series modeling with PyTorch LSTM.

---

## Project Overview

This project builds a deep learning model to forecast the number of hired and returned bikes in London's bike hire system (Santander Cycles). Using LSTM (Long Short-Term Memory) networks from PyTorch, the model aims to predict demand in 30-minute intervals across geographical clusters of bike stations.

---

## Data Source

The raw data is provided by [Transport for London (TfL) Cycling Data](https://cycling.data.tfl.gov.uk/). It contains timestamped records of bike hires and returns across London.
Weather data comes from [Open-meteo](https://open-meteo.com/).

---

## Key Features

- **Data Collection**:
  - Web scraping with **Beautiful Soup** to fetch TfL cycling data.

- **Preprocessing**:
  - Time-based aggregation to 30-minute intervals.
  - Station clustering using **KNN (scikit-learn)** to group stations into 30 geographic clusters.
  - Data manipulation using **Polars** and **NumPy**.

- **Modeling**:
  - Sequence prediction using **PyTorch LSTM** for time series forecasting.
  - Separate predictions for bike hires and returns per cluster.

- **Experiment Tracking**:
  - Experiment management and comparison using **MLflow**.

---

## Getting Started

```bash
# 1. Environment (uv installs Python 3.12 and the exact versions from uv.lock, PyTorch with CUDA 12.6)
uv sync

# 2. Database (TimescaleDB / PostgreSQL): data in `postgres`, Optuna studies in `optuna`, MLflow run metadata in `mlflow`
docker run -d --name timescaledb -p 5432:5432 -e POSTGRES_PASSWORD=postgres timescale/timescaledb:latest-pg15
psql -h localhost -U postgres -f sql/001_schema.sql
psql -h localhost -U postgres -f sql/003_create_mlflow_database.sql
psql -h localhost -U postgres -f sql/004_create_optuna_database.sql
cp .env.example .env

# 3. Tests (gpu / integration / artifacts tests skip themselves when CUDA, the DB or data/ are missing)
uv run pytest
```

### Pipeline order

| Step | Notebook | Script |
|---|---|---|
| Station name mapping & clustering (one-off) | `notebooks/station_name_mapping.ipynb` | – |
| Download raw TfL data | `notebooks/data-download.ipynb` | `python -m src.download` |
| Clean, aggregate, add features, load to DB | `notebooks/dataset_preprocessing.ipynb` | – |
| Fit per-cluster scalers on the train period | – | `python -m src.scaler --config configs/train.yaml` |
| Train & evaluate | `notebooks/training_notebook.ipynb` | `python -m src.training_script --config configs/train.yaml` |
| Hyperparameter tuning | `notebooks/tune_hyperparameters_notebook.ipynb` | `python -m src.training_script --tune` |
| Exploratory data analysis | `notebooks/exploratory-data-analysis.ipynb` | – |

**Train/val/test split:** fixed, non-overlapping date ranges `[start, end)` shared by all clusters, set in
`configs/train.yaml` (`data.train_period`, `data.val_period`, `data.test_period`). The split is not stored in the
database, so appending new data never moves rows between splits. The test period is held out from training and tuning.

Experiments are tracked by MLflow: run metadata in the `mlflow` PostgreSQL database, artifacts (models, scalers,
predictions) in `./mlartifacts`. Browse them with
`uv run mlflow ui --backend-store-uri postgresql+psycopg2://postgres:postgres@localhost:5432/mlflow`.

---

## Example Use Case

Forecasting bike demand for each cluster can help optimize bike distribution logistics, reduce shortages or surpluses, and ultimately improve the efficiency of the system.

---

## Future Plans

- **Model Deployment**:
  - Serve the model with **FastAPI** and containerize it using **Docker**.

- **Visualization & Interface**:
  - Build a user-friendly dashboard using **Streamlit** and **Plotly**.

- **Automation & Pipelines**:
  - Implement end-to-end ML pipelines to:
    - Automatically fetch new data
    - Retrain the model
    - Generate fresh predictions

---

## Tech Stack

- **Languages**: Python
- **ML/DL**: PyTorch, scikit-learn
- **Data Handling**: Polars, NumPy
- **Scraping**: BeautifulSoup
- **Tracking**: MLflow
- **DB**: PostgreSQL
- **Deployment (Planned)**: FastAPI, Docker
- **Visualization (Planned)**: Streamlit, Plotly
- **Pipelines (Planned)**: Airflow


---
