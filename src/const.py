import os

import torch
from dotenv import load_dotenv

from src.paths import PROJECT_ROOT

load_dotenv(PROJECT_ROOT / ".env")

# DATASET CONSTANTS
SEQ_LENGTH = 7 * 48  # 7 days * 48 half-hour intervals per day
PRED_LENGTH = 48  # Predict 48 steps (24 hours) ahead
REDUCE_DATASET_RATIO = 0.2
INTERVAL_MINUTES = 30
# Range limited by the available weather data (open-meteo CSV covers 2017-2023)
MIN_YEAR = 2017
MAX_YEAR = 2023
NUM_CLUSTERS = 30

# Chronological split, the same dates for every cluster: half-open [start, end) periods.
# Fixed dates keep each split unchanged when new data is appended to the table.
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
POSTGRES_URL = (
    f"postgresql://{POSTGRES_PARAMS['user']}:{POSTGRES_PARAMS['password']}"
    f"@{POSTGRES_PARAMS['host']}:{POSTGRES_PARAMS['port']}/{POSTGRES_PARAMS['database']}"
)

# MLFLOW CONSTANTS
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", (PROJECT_ROOT / "mlruns").as_uri())
MLFLOW_EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT_NAME", "london-city-bikes")
