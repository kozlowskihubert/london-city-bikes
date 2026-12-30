import os

import torch
from dotenv import load_dotenv

from src.paths import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

# DATASET CONSTANTS
SEQ_LENGTH = 7 * 48  # 7 days * 48 half-hour intervals per day
PRED_LENGTH = 48  # Predict 48 steps (24 hours) ahead
REDUCE_DATASET_RATIO = 1
INTERVAL_MINUTES = 30
MIN_YEAR = 2017
MAX_YEAR = 2026
NUM_CLUSTERS = 30

# Chronological split, the same dates for every cluster half-open [start, end) periods.
TRAIN_PERIOD = ("2017-01-01", "2022-01-01")
VAL_PERIOD = ("2022-01-01", "2023-01-01")
TEST_PERIOD = ("2023-01-01", "2024-01-01")

TARGET_COLUMNS = ['starts', 'ends']
FUTURE_COLUMNS = [
    'day_of_week',
    'hour_of_day',
    'month',
    'day_of_year',
    'is_peak',
    'temperature',
    'precipitation',
    'rain',
    'wind_speed',
    'holiday',
]
DATASET_COLUMNS = TARGET_COLUMNS + FUTURE_COLUMNS

# FEATURES CONSTANTS
WEEKDAY_MORNING_RUSH = (7, 10)
WEEKDAY_EVENING_RUSH = (17, 19)
WEEKEND_RUSH = (13, 19)

# MODEL CONSTANTS
BATCH_SIZE = 128 * 2
INPUT_SIZE = 12
FUTURE_FEATURE_SIZE = 10
HIDDEN_SIZE = 128
OUTPUT_SIZE = 2 * PRED_LENGTH
NUM_LAYERS = 1
NUM_EPOCHS = 5
USE_CLUSTER_EMBEDDING = True
CLUSTER_EMB_SIZE = 8

# TRAIN CONSTANTS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DROPOUT = 0
LEARNING_RATE = 0.0001
PATIENCE = 5

# POSTGRES CONSTANTS (override in .env, see .env.example)
POSTGRES_AGGREGATED_TABLE = "aggregatedrides"
POSTGRES_PARAMS = {
    "host": os.getenv("POSTGRES_HOST", "localhost"),
    "port": int(os.getenv("POSTGRES_PORT", "5432")),
    "database": os.getenv("POSTGRES_DB", "postgres"),
    "user": os.getenv("POSTGRES_USER", "postgres"),
    "password": os.getenv("POSTGRES_PASSWORD", "postgres"),
}


def postgres_url(database: str) -> str:
    """SQLAlchemy URL for a database on the project's PostgreSQL server.

    The driver is explicit: since SQLAlchemy 2.1 a bare "postgresql://" means psycopg 3, not psycopg2.
    """
    return (
        f"postgresql+psycopg2://{POSTGRES_PARAMS['user']}:{POSTGRES_PARAMS['password']}"
        f"@{POSTGRES_PARAMS['host']}:{POSTGRES_PARAMS['port']}/{database}"
    )


POSTGRES_URL = postgres_url(POSTGRES_PARAMS["database"])  # training data (aggregatedrides)

# OPTUNA CONSTANTS
OPTUNA_DB = os.getenv("OPTUNA_DB", "optuna")
OPTUNA_STORAGE_URL = os.getenv("OPTUNA_STORAGE_URL", postgres_url(OPTUNA_DB))

# MLFLOW CONSTANTS
MLFLOW_DB = os.getenv("MLFLOW_DB", "mlflow")
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", postgres_url(MLFLOW_DB))
MLFLOW_ARTIFACT_ROOT = os.getenv("MLFLOW_ARTIFACT_ROOT", (PROJECT_ROOT / "mlartifacts").as_uri())
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "london-city-bikes")
