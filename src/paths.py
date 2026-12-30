from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CONFIGS_DIR = PROJECT_ROOT / "configs"
SEARCH_SPACE_PATH = CONFIGS_DIR / "search_space.yaml"

DATA_DIR = PROJECT_ROOT / "data"

TF_CYCLING_DATA_DIR = DATA_DIR / "tfl_cycling_data"
NAME_MAPPING_DIR = DATA_DIR / "name_mapping"
STATION_LOCATIONS_DIR = DATA_DIR / "station_locations"
MODELS_DIR = DATA_DIR / "models"
PROCESSED_DATASET_DIR = DATA_DIR / "processed_dataset"
SCALER_DIR = DATA_DIR / "scalers"
RESULTS_DIR = DATA_DIR / "results"
DOCKING_STATIONS_DIR = DATA_DIR / "docking_stations_locations"

WEATHER_DATA_PATH = DATA_DIR / "open-meteo-51.49N0.16W23m.csv"
HOLIDAYS_DATA_PATH = DATA_DIR / "bank_holidays.csv"
NAME_MAPPING_PATH = NAME_MAPPING_DIR / "name_mapping_2.json"
STATION_LOCATIONS_PATH = STATION_LOCATIONS_DIR / "stations_locations.csv"

TRUE_VALUES_PATH = RESULTS_DIR / "true_values.npy"
PREDICTIONS_PATH = RESULTS_DIR / "predictions.npy"
