from typing import Dict, Optional

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.mlflow_logging import log_metrics

TARGET_NAMES = ("Starts", "Ends")


def calculate_smape(y_true, y_pred, epsilon=1e-10):
    """
    Calculate Symmetric Mean Absolute Percentage Error
    Handles zero values by adding a small epsilon
    """
    return 200 * np.mean(np.abs(y_pred - y_true) / (np.abs(y_pred) + np.abs(y_true) + epsilon))


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": np.sqrt(mse),
        "R2": r2_score(y_true, y_pred),
        "sMAPE": calculate_smape(y_true, y_pred),
    }


def with_prefix(prefix: str, metrics: Dict[str, float]) -> Dict[str, float]:
    return {f"{prefix}_{name}": value for name, value in metrics.items()}


def calculate_peak_metrics(y_true, y_pred, is_peak, peak_value=1):
    """
    Calculate MAE, RMSE and sMAPE for samples where is_peak == peak_value
    """
    mask = is_peak == peak_value
    if not mask.any():
        return None, None, None

    metrics = regression_metrics(y_true[mask], y_pred[mask])
    return metrics["MAE"], metrics["RMSE"], metrics["sMAPE"]


def evaluate_predictions(
    all_true: np.ndarray,
    all_preds: np.ndarray,
    metadata: Optional[Dict[str, np.ndarray]] = None,
    timepoint_eval: bool = True,
    log_to_mlflow: bool = True,
) -> Dict[str, float]:
    """
    Evaluate predictions with multiple metrics and breakdowns

    Parameters:
    - all_true: numpy array of true values (samples, pred_length, 2)
    - all_preds: numpy array of predictions (samples, pred_length, 2)
    - metadata: per-timepoint DayOfWeek (1=Mon..7=Sun), Holiday and IsPeak arrays for segmentation
    - timepoint_eval: whether to evaluate metrics for each timepoint in the prediction horizon
    - log_to_mlflow: log metrics to the active MLflow run

    Returns a flat dict of overall and segment metrics (e.g. "MAE", "Starts_RMSE", "Weekend_R2").
    """
    true_flat = all_true.reshape(-1, all_true.shape[-1])  # (samples*pred_length, 2)
    preds_flat = all_preds.reshape(-1, all_preds.shape[-1])

    metrics = regression_metrics(true_flat, preds_flat)
    for i, target in enumerate(TARGET_NAMES):
        metrics.update(with_prefix(target, regression_metrics(true_flat[:, i], preds_flat[:, i])))

    day_metrics = {}
    if metadata is not None:
        day_of_week = metadata["DayOfWeek"]
        holiday = metadata["Holiday"]
        segments = {
            "Weekend": (day_of_week >= 6) | (holiday == 1),
            "Weekday": (day_of_week < 6) & (holiday == 0),
        }
        if "IsPeak" in metadata:
            segments["Peak"] = metadata["IsPeak"] == 1
            segments["No_Peak"] = metadata["IsPeak"] == 0

        for name, mask in segments.items():
            if mask.any():
                metrics.update(with_prefix(name, regression_metrics(true_flat[mask], preds_flat[mask])))

        for day in range(1, 8):
            mask = day_of_week == day
            if mask.any():
                day_metrics[day] = regression_metrics(true_flat[mask], preds_flat[mask])

    timepoint_metrics = {}
    if timepoint_eval:
        timepoint_metrics = {
            t: regression_metrics(all_true[:, t, :], all_preds[:, t, :]) for t in range(all_true.shape[1])
        }

    if log_to_mlflow:
        log_metrics(metrics)
        for day, values in day_metrics.items():
            log_metrics(with_prefix("Day", values), step=day)
        for t, values in timepoint_metrics.items():
            log_metrics(with_prefix("Timepoint", values), step=t)

    return metrics
