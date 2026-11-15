# London City Bike Demand Forecasting

Predicting bike hire and return demand in the London City Bike system using time series modeling with PyTorch LSTM.

---

## Project Overview

This project builds a deep learning model to forecast the number of hired and returned bikes in London's bike hire system. Using LSTM (Long Short-Term Memory) networks from PyTorch, the model aims to predict demand in 30-minute intervals across geographical clusters of bike stations.

---

## Data Source

The raw data is provided by [Transport for London (TfL) Cycling Data](https://cycling.data.tfl.gov.uk/). It contains timestamped records of bike hires and returns across London.
Weather data comes from [Open-meteo](https://open-meteo.com/).

---

## Key Features

- **Data Collection**:  
  - Web scraping with **Beautiful Soup** and **Selenium** to fetch TfL cycling data.

- **Preprocessing**:
  - Time-based aggregation to 30-minute intervals.
  - Station clustering using **KNN (scikit-learn)** to group stations into 30 geographic clusters.
  - Efficient data manipulation using **Polars** and **NumPy**.

- **Modeling**:
  - Sequence prediction using **PyTorch LSTM** for time series forecasting.
  - Separate predictions for bike hires and returns per cluster.

- **Experiment Tracking**:
  - Experiment management and comparison using **MLflow**.

---

## Getting Started

```bash
# 1. Environment (Python 3.9+, install PyTorch for your CUDA version first)
pip install -r requirements-dev.txt
pip install -e . --no-deps

# 2. Database (TimescaleDB / PostgreSQL)
docker run -d --name timescaledb -p 5432:5432 -e POSTGRES_PASSWORD=postgres timescale/timescaledb:latest-pg15
psql -h localhost -U postgres -f sql/001_schema.sql
cp .env.example .env   # adjust credentials if needed

# 3. Tests
pytest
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
| Exploratory data analysis | `notebooks/exploratory-data-analysis-duckdb.ipynb` | – |

**Train/val/test split:** fixed, non-overlapping date ranges `[start, end)` shared by all clusters, set in
`configs/train.yaml` (`data.train_period`, `data.val_period`, `data.test_period`). The split is not stored in the
database, so appending new data never moves rows between splits. The test period is held out from training and tuning.
Databases created with the earlier `split` column can drop it with `psql -f sql/002_drop_split_column.sql`.

Experiments are tracked in `./mlruns`: `mlflow ui --backend-store-uri ./mlruns`.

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
    - Store predictions in a **database**

---

## Tech Stack

- **Languages**: Python
- **ML/DL**: PyTorch, scikit-learn
- **Data Handling**: Polars, NumPy
- **Scraping**: Selenium, BeautifulSoup
- **Tracking**: MLflow
- **Deployment (Planned)**: FastAPI, Docker
- **Visualization (Planned)**: Streamlit, Plotly
- **Pipelines (Planned)**: Airflow
- **DB (Planned)**: PostgreSQL / SQLite

---
