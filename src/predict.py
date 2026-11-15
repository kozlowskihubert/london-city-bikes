from typing import Dict, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.const import DEVICE, FUTURE_COLUMNS, PRED_LENGTH
from src.dataset import batch_to_device
from src.scaler import ScalerManager

# Future-feature columns used to segment metrics (indices into FUTURE_COLUMNS)
METADATA_COLUMNS = {
    "DayOfWeek": FUTURE_COLUMNS.index("day_of_week"),
    "Holiday": FUTURE_COLUMNS.index("holiday"),
    "IsPeak": FUTURE_COLUMNS.index("is_peak"),
}


def predict(
    model: torch.nn.Module,
    dataloader: DataLoader,
    extract_metadata: bool = True,
    scalers: Optional[Dict] = None,
) -> Tuple[np.ndarray, np.ndarray, Optional[Dict[str, np.ndarray]]]:
    """
    Predict on a dataloader and inverse-transform to real ride counts.

    Returns predictions and true values of shape (samples, PRED_LENGTH, 2) and,
    optionally, per-timepoint metadata (DayOfWeek, Holiday, IsPeak) for metric segmentation.
    """
    model.eval()
    scalers = scalers if scalers is not None else ScalerManager().get_all_scalers()

    predictions_list, true_values_list, metadata_list = [], [], []

    with torch.no_grad():
        for batch in dataloader:
            x, future, y, cluster_id = batch_to_device(batch, DEVICE)
            predictions = model(x, future, cluster_id).cpu().numpy().reshape(-1, PRED_LENGTH, 2)
            cluster_ids = cluster_id.cpu().numpy()

            predictions_list.append(inverse_transform_by_cluster(predictions, cluster_ids, scalers))
            true_values_list.append(inverse_transform_by_cluster(y.cpu().numpy(), cluster_ids, scalers))
            if extract_metadata:
                metadata_list.append(future[:, :, list(METADATA_COLUMNS.values())].cpu().numpy())

    metadata = build_metadata(np.concatenate(metadata_list)) if extract_metadata else None
    return np.vstack(predictions_list), np.vstack(true_values_list), metadata


def build_metadata(scaled_future: np.ndarray) -> Dict[str, np.ndarray]:
    """Convert MinMax-scaled metadata columns (samples, PRED_LENGTH, 3) to flat integer arrays."""
    flat = scaled_future.reshape(-1, len(METADATA_COLUMNS))
    day_of_week, holiday, is_peak = flat.T
    return {
        "DayOfWeek": (day_of_week * 6 + 1).round().astype(int),  # scaled from range 1..7
        "Holiday": holiday.round().astype(int),
        "IsPeak": is_peak.round().astype(int),
    }


def inverse_transform_by_cluster(values: np.ndarray, cluster_ids: np.ndarray, scalers: Dict) -> np.ndarray:
    """Apply each cluster's scaler to the target columns of (samples, PRED_LENGTH, 2) values."""
    transformed = np.empty_like(values)
    for cluster in np.unique(cluster_ids):
        mask = cluster_ids == cluster
        transformed[mask] = inverse_transform_targets(
            values[mask].reshape(-1, 2), scalers[cluster]
        ).reshape(-1, PRED_LENGTH, 2)
    return transformed


def inverse_transform_targets(targets: np.ndarray, scaler) -> np.ndarray:
    """Inverse-transform the first two (target) columns, padding the remaining features with zeros."""
    padding = np.zeros((targets.shape[0], scaler.n_features_in_ - 2))
    return scaler.inverse_transform(np.hstack([targets, padding]))[:, :2]
