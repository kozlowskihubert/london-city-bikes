import torch

# DATASET CONSTANTS
SEQ_LENGTH = 7 * 48  # 7 days * 48 half-hour intervals per day
PRED_LENGTH = 48  # Predict 48 steps (24 hours) ahead
REDUCE_DATASET_RATIO = 0.2 #0.02
INTERVAL_MINUTES = 30
MIN_YEAR = 2016
MAX_YEAR = 2023
NUM_CLUSTERS = 30

DATSET_COLUMNS = [ 'starts',
                    'ends',
                    'day_of_week',
                    'hour_of_day',
                    'month',
                    'day_of_year',
                    'is_peak',
                    'temperature',
                    'precipitation',
                    'rain',
                    'wind_speed',
                    'holiday']

# FEATURES CONSTANTS
WEEKDAY_MORNING_RUSH = (7, 10)
WEEKDAY_EVENING_RUSH = (17, 19)
WEEKEND_RUSH = (13, 19)

# MODEL CONSTANTS
TRAIN_RATIO = 0.8  # 80% training, 20% validation
BATCH_SIZE = 128 * 2
INPUT_SIZE = 12
FUTURE_FEATURE_SIZE = 10
HIDDEN_SIZE = 128
OUTPUT_SIZE = 2 * PRED_LENGTH
NUM_LAYERS = 1
NUM_EPOCHS = 5
USE_CLUSTER_EMBEDDING = True

# TRAIN CONSTANTS
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DROPOUT = 0
LEARNING_RATE = 0.0001

# POSTGRES CONSTANTS
POSTGRES_AGGREGATED_TABLE = "aggregatedrides"
POSTGRES_PARAMS = {
    "host": "localhost",
    "port": 5432,
    "database": "postgres",
    "user": "postgres",
    "password": "postgres"
}