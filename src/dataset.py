from typing import Any, Dict, Iterable, List, Optional, Tuple

import polars as pl
import torch
from torch.utils.data import Dataset, DataLoader

from src.const import (
    SEQ_LENGTH,
    PRED_LENGTH,
    REDUCE_DATASET_RATIO,
    BATCH_SIZE,
    DATSET_COLUMNS,
)
from src.scaler import ScalerManager
from src.database import load_data_from_postgres

class TimeSeriesDataset(Dataset):
    def __init__(
        self, 
        data, 
        scalers, 
        reduce_dataset_ratio=REDUCE_DATASET_RATIO
    ) -> None:
        self.data: Dict[int, pl.DataFrame] = data
        self.scalers: Dict[int, Any] = scalers
        self.seq_length: int = SEQ_LENGTH
        self.pred_length: int = PRED_LENGTH
        self.reduce_dataset_ratio: float = reduce_dataset_ratio
        self.samples: List[Tuple[int, Any, int]] = self._prepare_samples()

    def _prepare_samples(self) -> List[Tuple[int, Any, int]]:
        all_samples: List[Tuple[int, Any, int]] = []

        for cluster, df in self.data.items():
            #TODO Try to filter out these columns earlier
            cluster_data = df.select(
                DATSET_COLUMNS
            ).to_numpy()
            scaler = self.scalers[cluster]
            cluster_data = scaler.transform(cluster_data)
            total_sequences = len(cluster_data) - self.seq_length - self.pred_length + 1
            dataset_size = int(total_sequences)

            start_idx = 0
            end_idx = int(dataset_size * self.reduce_dataset_ratio)
            
            for idx in range(start_idx, end_idx):
                all_samples.append((cluster, cluster_data, idx))

        return all_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        cluster_id, cluster_data, i = self.samples[idx]

        x = cluster_data[i:i + self.seq_length]
        future_feature = cluster_data[i + self.seq_length:i + self.seq_length + self.pred_length, 2:]
        y = cluster_data[i + self.seq_length:i + self.seq_length + self.pred_length, :2]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(future_feature, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(cluster_id, dtype=torch.long)
        )

def filter_years(
    df_all: pl.DataFrame, 
    years: Iterable[int]
) -> pl.DataFrame:
    # TODO konwersja do datetime powinna być zrobiona wcześniej
    df_all = df_all.with_columns(
        pl.col("Interval").str.to_datetime().alias("Interval")
    )
    return df_all.filter(
        (pl.col("Interval").dt.year() >= min(years)) & 
        (pl.col("Interval").dt.year() <= max(years))
    )

def exclude_clusters(
    df_all: pl.DataFrame,
    exclude_clusters: Iterable[int]
) -> pl.DataFrame:
    exclude_set = set(exclude_clusters)
    return df_all.filter(
        ~pl.col("Cluster").is_in(exclude_set)
    )

def group_by_cluster(df: pl.DataFrame) -> dict[int, pl.DataFrame]:

    clusters = df.select("cluster").unique().to_series().to_list()

    data_by_cluster = {
        cluster: df.filter(pl.col("cluster") == cluster)
        for cluster in clusters
    }
    return data_by_cluster

def get_dataloader(
    split: str,
    exclude_clusters: Optional[Iterable[int]] = None,
    years: Optional[Iterable[int]] = None,
    batch_size=BATCH_SIZE
):

    df_all = load_data_from_postgres(
        split=split,
        years=years,
        exclude_clusters=exclude_clusters
    )

    scalers = ScalerManager().get_all_scalers()

    data_by_cluster = group_by_cluster(df_all)

    dataset = TimeSeriesDataset(data_by_cluster, scalers)

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        num_workers=1
    )

    return loader