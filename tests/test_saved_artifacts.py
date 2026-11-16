"""The real artifacts in data/ (fitted scalers, trained checkpoints) must stay loadable after library upgrades.

These files are not in git, so the tests skip when they are missing (e.g. on CI or a fresh clone).
Warnings are turned into errors: scikit-learn signals a pickle from another version with
InconsistentVersionWarning, which would otherwise pass unnoticed.
"""
import pickle
import warnings

import numpy as np
import pytest
import torch

from src.const import DATASET_COLUMNS, FUTURE_FEATURE_SIZE, INPUT_SIZE, NUM_CLUSTERS, OUTPUT_SIZE, PRED_LENGTH
from src.model import LSTMModel
from src.paths import MODELS_DIR, SCALER_DIR

pytestmark = pytest.mark.artifacts

SCALER_PATHS = sorted(SCALER_DIR.glob("*_cluster_scaler.pkl"))
CHECKPOINT_PATHS = sorted(MODELS_DIR.glob("*_checkpoint.pth"))


@pytest.mark.skipif(not SCALER_PATHS, reason=f"no fitted scalers in {SCALER_DIR}")
def test_all_cluster_scalers_load_without_version_warnings():
    assert len(SCALER_PATHS) == NUM_CLUSTERS
    sample = np.ones((3, len(DATASET_COLUMNS)))

    for path in SCALER_PATHS:
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            with open(path, "rb") as f:
                scaler = pickle.load(f)
            scaled = scaler.transform(sample)
        assert scaler.n_features_in_ == len(DATASET_COLUMNS), path.name
        assert np.isfinite(scaled).all(), path.name


def model_from_state_dict(state_dict) -> LSTMModel:
    """Rebuild the architecture a checkpoint was trained with from its tensor shapes."""
    num_layers = sum(key.startswith("lstm.weight_ih_l") for key in state_dict)
    return LSTMModel(
        input_size=INPUT_SIZE,
        hidden_size=state_dict["lstm.weight_hh_l0"].shape[1],
        future_feature_size=FUTURE_FEATURE_SIZE,
        output_size=OUTPUT_SIZE,
        pred_length=PRED_LENGTH,
        num_layers=num_layers,
        dropout=0.0,
        use_cluster_embedding="cluster_embedding.weight" in state_dict,
    )


@pytest.mark.skipif(not CHECKPOINT_PATHS, reason=f"no checkpoints in {MODELS_DIR}")
@pytest.mark.parametrize("path", CHECKPOINT_PATHS, ids=lambda p: p.name)
def test_checkpoint_loads_and_predicts(path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = model_from_state_dict(checkpoint["model_state_dict"])
    model.load_state_dict(checkpoint["model_state_dict"])  # strict: every key and shape must match
    model.eval()

    x = torch.rand(2, 10, INPUT_SIZE)
    future = torch.rand(2, PRED_LENGTH, FUTURE_FEATURE_SIZE)
    with torch.no_grad():
        out = model(x, future, torch.zeros(2, dtype=torch.long))
    assert out.shape == (2, OUTPUT_SIZE)
    assert torch.isfinite(out).all()

    optimizer = torch.optim.Adam(model.parameters())
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])  # resuming training needs this too
