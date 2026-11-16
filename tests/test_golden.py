"""Golden (regression) tests: compare numbers against reference outputs saved in a known-good environment.

The files in tests/golden/ were produced by `python -m tests.test_golden --regenerate` in the reference
environment (see tests/golden/ENVIRONMENT.txt). They pin down numerical behaviour across library upgrades:
- golden_scaler.pkl: a scaler pickled by the reference scikit-learn, must still load and transform the same,
- golden_model.pt: fixed model weights, forward pass and a short deterministic training run must match,
- golden.npz / golden_metrics.json: the expected arrays and metrics.

Regenerate ONLY in the reference environment, after an intentional change to the model or the metrics.
Regenerating in a new environment would make these tests pass trivially and hide real differences.
"""
import json
import pickle
import platform
import sys
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import polars as pl
import pytest
import torch

from src import dataset, predict, train
from src.const import DATASET_COLUMNS
from src.metrics import evaluate_predictions
from src.model import LinearWeightedMSELoss
from tests.helpers import PRED, SEQ, make_frame, make_loader, make_model

GOLDEN_DIR = Path(__file__).parent / "golden"
FORWARD_TOL = {"rtol": 1e-5, "atol": 1e-6}   # same weights, same input: only kernel-level float noise
TRAINED_TOL = {"rtol": 1e-4, "atol": 1e-5}   # a few optimizer steps let small differences accumulate


def compute_outputs(frame: pl.DataFrame, scaler, state_dict) -> Tuple[Dict[str, np.ndarray], Dict[str, float]]:
    """Everything the golden test compares (arrays, metrics), computed deterministically on the CPU."""
    loader = make_loader(frame, scaler)
    model = make_model()
    model.load_state_dict(state_dict)
    model.eval()

    x, future, y, cluster_id = next(iter(loader))
    with torch.no_grad():
        forward = model(x, future, cluster_id)
        loss = LinearWeightedMSELoss()(forward, y.reshape(forward.shape))

    preds_before, true_vals, metadata = predict.predict(model, loader, scalers={0: scaler})
    metrics = evaluate_predictions(true_vals, preds_before, metadata, log_to_mlflow=False)

    torch.manual_seed(123)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    model, _ = train.train_model(loader, loader, model, LinearWeightedMSELoss(), optimizer,
                                 num_epochs=3, patience=None, log_to_mlflow=False)
    preds_after, _, _ = predict.predict(model, loader, scalers={0: scaler})

    arrays = {
        "scaled": scaler.transform(frame.to_numpy()),
        "forward": forward.numpy(),
        "loss": np.array(loss.item()),
        "preds_before": preds_before,
        "true_vals": true_vals,
        "preds_after": preds_after,
    }
    return arrays, metrics


def _load_scaler():
    with open(GOLDEN_DIR / "golden_scaler.pkl", "rb") as f:
        return pickle.load(f)


def _load_frame() -> pl.DataFrame:
    return pl.DataFrame(np.load(GOLDEN_DIR / "golden.npz")["frame"], schema=DATASET_COLUMNS, orient="row")


@pytest.fixture(scope="module")
def golden():
    if not (GOLDEN_DIR / "golden.npz").exists():
        pytest.fail("Golden files missing; generate them in the reference environment (see module docstring).")
    expected = dict(np.load(GOLDEN_DIR / "golden.npz"))
    expected_metrics = json.loads((GOLDEN_DIR / "golden_metrics.json").read_text())
    return expected, expected_metrics


@pytest.fixture
def actual(small_windows):
    frame = _load_frame()
    state_dict = torch.load(GOLDEN_DIR / "golden_model.pt", map_location="cpu", weights_only=True)
    return compute_outputs(frame, _load_scaler(), state_dict)


def test_scaler_pickle_loads_and_transforms_the_same(golden, actual):
    np.testing.assert_allclose(actual[0]["scaled"], golden[0]["scaled"], **FORWARD_TOL)


def test_forward_pass_and_loss_match(golden, actual):
    np.testing.assert_allclose(actual[0]["forward"], golden[0]["forward"], **FORWARD_TOL)
    np.testing.assert_allclose(actual[0]["loss"], golden[0]["loss"], **FORWARD_TOL)


def test_predict_matches(golden, actual):
    np.testing.assert_allclose(actual[0]["preds_before"], golden[0]["preds_before"], **FORWARD_TOL)
    np.testing.assert_allclose(actual[0]["true_vals"], golden[0]["true_vals"], **FORWARD_TOL)


def test_short_training_run_matches(golden, actual):
    np.testing.assert_allclose(actual[0]["preds_after"], golden[0]["preds_after"], **TRAINED_TOL)


def test_metrics_match(golden, actual):
    expected_metrics, actual_metrics = golden[1], actual[1]
    assert actual_metrics.keys() == expected_metrics.keys()
    for name, value in expected_metrics.items():
        assert actual_metrics[name] == pytest.approx(value, rel=1e-5, abs=1e-8), name


def regenerate() -> None:
    """Write the golden files from the current environment. Run only in the reference environment."""
    import sklearn
    from sklearn.preprocessing import MinMaxScaler

    dataset.SEQ_LENGTH, dataset.PRED_LENGTH = SEQ, PRED  # same patching as the small_windows fixture
    predict.PRED_LENGTH = PRED
    train.DEVICE = predict.DEVICE = torch.device("cpu")

    GOLDEN_DIR.mkdir(exist_ok=True)
    frame = make_frame(30)
    with open(GOLDEN_DIR / "golden_scaler.pkl", "wb") as f:
        pickle.dump(MinMaxScaler().fit(frame.to_numpy()), f)
    torch.save(make_model().state_dict(), GOLDEN_DIR / "golden_model.pt")

    state_dict = torch.load(GOLDEN_DIR / "golden_model.pt", map_location="cpu", weights_only=True)
    arrays, metrics = compute_outputs(frame, _load_scaler(), state_dict)
    np.savez(GOLDEN_DIR / "golden.npz", frame=frame.to_numpy(), **arrays)
    (GOLDEN_DIR / "golden_metrics.json").write_text(json.dumps(metrics, indent=2))
    (GOLDEN_DIR / "ENVIRONMENT.txt").write_text(
        f"python {sys.version.split()[0]} ({platform.platform()})\n"
        f"torch {torch.__version__}\nnumpy {np.__version__}\npolars {pl.__version__}\nscikit-learn {sklearn.__version__}\n"
    )
    print(f"Golden files written to {GOLDEN_DIR}")


if __name__ == "__main__":
    if "--regenerate" not in sys.argv:
        sys.exit("Usage: python -m tests.test_golden --regenerate  (reference environment only)")
    regenerate()
