from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import polars as pl
import torch
from torch.utils.data import DataLoader, Dataset

from src.const import (
    BATCH_SIZE,
    DATASET_COLUMNS,
    PRED_LENGTH,
    REDUCE_DATASET_RATIO,
    SEQ_LENGTH,
)
from src.database import load_data_from_postgres
from src.scaler import ScalerManager

Batch = Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]


class TimeSeriesDataset(Dataset):
    """Sliding-window samples per cluster: (history, future features, targets, cluster id)."""

    def __init__(
        self,
        data: Dict[int, pl.DataFrame],
        scalers: Dict[int, Any],
        reduce_dataset_ratio: float = REDUCE_DATASET_RATIO,
    ) -> None:
        self.data = data
        self.scalers = scalers
        self.seq_length = SEQ_LENGTH
        self.pred_length = PRED_LENGTH
        self.reduce_dataset_ratio = reduce_dataset_ratio
        self.samples: List[Tuple[int, np.ndarray, int]] = self._prepare_samples()

    def _prepare_samples(self) -> List[Tuple[int, np.ndarray, int]]:
        all_samples = []

        for cluster, df in self.data.items():
            cluster_data = self.scalers[cluster].transform(df.select(DATASET_COLUMNS).to_numpy())
            total_sequences = len(cluster_data) - self.seq_length - self.pred_length + 1
            num_samples = int(total_sequences * self.reduce_dataset_ratio)

            all_samples.extend((cluster, cluster_data, idx) for idx in range(num_samples))

        return all_samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Batch:
        cluster_id, cluster_data, i = self.samples[idx]
        future_slice = slice(i + self.seq_length, i + self.seq_length + self.pred_length)

        x = cluster_data[i:i + self.seq_length]
        future_feature = cluster_data[future_slice, 2:]
        y = cluster_data[future_slice, :2]

        return (
            torch.tensor(x, dtype=torch.float32),
            torch.tensor(future_feature, dtype=torch.float32),
            torch.tensor(y, dtype=torch.float32),
            torch.tensor(cluster_id, dtype=torch.long),
        )


def batch_to_device(batch: Batch, device: torch.device) -> Batch:
    """Move (x, future, y, cluster_id) batch to the target device."""
    return tuple(tensor.to(device) for tensor in batch)


def group_by_cluster(df: pl.DataFrame) -> Dict[int, pl.DataFrame]:
    return {
        cluster: cluster_df
        for (cluster,), cluster_df in df.partition_by("cluster", as_dict=True, maintain_order=True).items()
    }


def get_dataset(
    period: Sequence[str],
    exclude_clusters: Optional[Iterable[int]] = None,
    reduce_dataset_ratio: float = REDUCE_DATASET_RATIO,
) -> TimeSeriesDataset:
    """Dataset of one split period [start, end). Windows never cross the period's boundaries."""
    df = load_data_from_postgres(period=period, exclude_clusters=exclude_clusters)
    if df.is_empty():
        raise ValueError(f"No rows in period {list(period)}; check the split dates against the loaded data.")
    scalers = ScalerManager().get_all_scalers()
    return TimeSeriesDataset(group_by_cluster(df), scalers, reduce_dataset_ratio)


def get_dataloader(
    period: Sequence[str],
    exclude_clusters: Optional[Iterable[int]] = None,
    batch_size: int = BATCH_SIZE,
    reduce_dataset_ratio: float = REDUCE_DATASET_RATIO,
    num_workers: int = 0,
    shuffle: bool = False,
) -> DataLoader:
    dataset = get_dataset(period, exclude_clusters, reduce_dataset_ratio)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
