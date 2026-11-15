import pickle
from pathlib import Path
from typing import Dict, Union

import polars as pl
from sklearn.preprocessing import MinMaxScaler

from src.const import DATASET_COLUMNS
from src.paths import SCALER_DIR

SCALER_FILENAME_SUFFIX = "_cluster_scaler.pkl"


class ScalerManager:
    """Handles creation and caching of MinMaxScalers for each cluster"""

    def __init__(self, scaler_dir: Union[str, Path] = SCALER_DIR):
        self.scaler_dir = Path(scaler_dir)
        self.scaler_dir.mkdir(parents=True, exist_ok=True)
        self.scalers: Dict[int, MinMaxScaler] = {}

    def _scaler_path(self, cluster: int) -> Path:
        return self.scaler_dir / f"{cluster}{SCALER_FILENAME_SUFFIX}"

    def get_scaler(self, cluster: int) -> MinMaxScaler:
        """Retrieves a cached scaler or loads from disk"""
        if cluster not in self.scalers:
            scaler_path = self._scaler_path(cluster)
            if not scaler_path.exists():
                raise ValueError(f"Scaler for cluster {cluster} not found. Call create_scaler() first.")
            with open(scaler_path, "rb") as f:
                self.scalers[cluster] = pickle.load(f)
        return self.scalers[cluster]

    def create_scaler(self, df: pl.DataFrame, cluster: int) -> None:
        """Creates and saves a scaler for a specific cluster"""
        cluster_data = df.filter(pl.col("cluster") == cluster).select(DATASET_COLUMNS).to_numpy()
        scaler = MinMaxScaler().fit(cluster_data)

        self.scalers[cluster] = scaler
        with open(self._scaler_path(cluster), "wb") as f:
            pickle.dump(scaler, f)

    def create_all_scalers(self, df: pl.DataFrame) -> None:
        """Creates scalers for all clusters in the DataFrame"""
        for cluster in df["cluster"].unique().to_list():
            self.create_scaler(df, int(cluster))

    def get_all_scalers(self) -> Dict[int, MinMaxScaler]:
        """Returns all scalers saved in scaler_dir, keyed by cluster id."""
        clusters = (
            int(path.name[:-len(SCALER_FILENAME_SUFFIX)])
            for path in self.scaler_dir.glob(f"*{SCALER_FILENAME_SUFFIX}")
        )
        return {cluster: self.get_scaler(cluster) for cluster in clusters}


if __name__ == "__main__":
    import argparse

    from src.database import load_data_from_postgres
    from src.training_script import load_config

    parser = argparse.ArgumentParser(description="Fit per-cluster scalers on the train period only.")
    parser.add_argument("--config", default="configs/train.yaml", help="Config whose data.train_period is used.")
    train_period = load_config(parser.parse_args().config)["data"]["train_period"]

    print(f"Fitting scalers on train period {train_period}")
    ScalerManager().create_all_scalers(load_data_from_postgres(period=train_period))
