"""Small synthetic data and models shared by the tests (no database, no real artifacts needed)."""
import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader

from src import dataset
from src.const import DATASET_COLUMNS, FUTURE_COLUMNS
from src.model import LSTMModel

SEQ, PRED = 4, 2  # tiny history / horizon, patched in by the `small_windows` fixture (conftest.py)


def make_frame(n_rows: int, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    interval = np.arange(n_rows)
    return pl.DataFrame({
        "starts": rng.integers(0, 20, n_rows).astype(float),
        "ends": rng.integers(0, 20, n_rows).astype(float),
        "day_of_week": (interval // 4) % 7 + 1.0,
        "hour_of_day": interval % 24 * 1.0,
        "month": np.ones(n_rows),
        "day_of_year": interval % 365 + 1.0,
        "is_peak": (interval % 3 == 0) * 1.0,
        "temperature": rng.normal(10, 5, n_rows),
        "precipitation": rng.random(n_rows),
        "rain": rng.random(n_rows),
        "wind_speed": rng.random(n_rows) * 30,
        "holiday": (interval % 5 == 0) * 1.0,
    }).select(DATASET_COLUMNS)


def make_loader(df: pl.DataFrame, scaler, shuffle=False) -> DataLoader:
    ds = dataset.TimeSeriesDataset({0: df}, {0: scaler}, reduce_dataset_ratio=1.0)
    return DataLoader(ds, batch_size=8, shuffle=shuffle)


def make_model() -> LSTMModel:
    torch.manual_seed(0)
    return LSTMModel(
        input_size=len(DATASET_COLUMNS), hidden_size=8, future_feature_size=len(FUTURE_COLUMNS),
        output_size=2 * PRED, pred_length=PRED, dropout=0.0, num_clusters=1,
    )
