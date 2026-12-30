import numpy as np
import pytest

from src import metrics


def test_smape_zero():
    y = np.array([1, 2, 3])
    assert metrics.calculate_smape(y, y) == 0


def test_smape_nonzero():
    assert metrics.calculate_smape(np.array([1, 2]), np.array([2, 4])) > 0


def test_peak_metrics_empty():
    y = np.array([1, 2, 3])
    mae, rmse, smape = metrics.calculate_peak_metrics(y, y, np.array([0, 0, 0]))
    assert mae is None and rmse is None and smape is None


def test_peak_metrics_values():
    y_true = np.array([1, 2, 3])
    y_pred = np.array([1, 3, 2])
    is_peak = np.array([1, 0, 1])
    mae, rmse, smape = metrics.calculate_peak_metrics(y_true, y_pred, is_peak)
    assert mae == pytest.approx(0.5)
    assert rmse == pytest.approx(np.sqrt(0.5))
    assert smape >= 0


def test_evaluate_predictions_simple():
    zeros = np.zeros((2, 2, 2))
    result = metrics.evaluate_predictions(zeros, zeros, log_to_mlflow=False)
    assert result["MAE"] == 0
    assert result["sMAPE"] == 0
    assert result["Starts_MAE"] == 0 and result["Ends_MAE"] == 0


def test_friday_is_weekday_not_weekend():
    # 1 sample x 3 timepoints: Friday, Saturday, Sunday (Polars weekday: 1=Mon .. 7=Sun)
    all_true = np.array([[[10, 10], [0, 0], [0, 0]]], dtype=float)
    all_preds = np.array([[[12, 12], [1, 1], [1, 1]]], dtype=float)
    metadata = {
        "DayOfWeek": np.array([5, 6, 7]),
        "Holiday": np.array([0, 0, 0]),
        "IsPeak": np.array([0, 0, 0]),
    }

    result = metrics.evaluate_predictions(all_true, all_preds, metadata, timepoint_eval=False, log_to_mlflow=False)

    assert result["Weekday_MAE"] == pytest.approx(2.0)  # Friday only
    assert result["Weekend_MAE"] == pytest.approx(1.0)  # Saturday + Sunday


def test_holiday_counts_as_weekend():
    all_true = np.zeros((1, 2, 2))
    all_preds = np.array([[[3, 3], [1, 1]]], dtype=float)
    metadata = {"DayOfWeek": np.array([2, 2]), "Holiday": np.array([1, 0])}

    result = metrics.evaluate_predictions(all_true, all_preds, metadata, timepoint_eval=False, log_to_mlflow=False)

    assert result["Weekend_MAE"] == pytest.approx(3.0)
    assert result["Weekday_MAE"] == pytest.approx(1.0)
