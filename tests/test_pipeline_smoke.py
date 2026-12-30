"""End-to-end smoke test of training_pipeline: train -> save -> MLflow log -> evaluate, on tiny synthetic data.

The database and the real data/ directory are replaced with synthetic loaders and tmp_path, so this test
checks how the libraries work together (torch save/load, MLflow tracking and model logging, sklearn pickles),
not model quality.
"""
import pickle

import mlflow
import mlflow.pytorch
import numpy as np
import pytest
import torch
from sklearn.preprocessing import MinMaxScaler

from src import mlflow_logging, predict
from src import training_script as ts
from src.model import LinearWeightedMSELoss
from tests.helpers import PRED, make_frame, make_loader, make_model


@pytest.fixture
def isolated_pipeline(small_windows, tmp_path, monkeypatch):
    """Route every side effect of training_pipeline (files, MLflow runs) into tmp_path."""
    df_train, df_val = make_frame(60), make_frame(40, seed=1)
    scaler = MinMaxScaler().fit(df_train.to_numpy())

    scaler_dir = tmp_path / "scalers"
    scaler_dir.mkdir()
    with open(scaler_dir / "0_cluster_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)

    results_dir = tmp_path / "results"
    monkeypatch.setattr(ts, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(ts, "RESULTS_DIR", results_dir)
    monkeypatch.setattr(ts, "TRUE_VALUES_PATH", results_dir / "true_values.npy")
    monkeypatch.setattr(ts, "PREDICTIONS_PATH", results_dir / "predictions.npy")
    monkeypatch.setattr(ts, "SCALER_DIR", scaler_dir)

    # Throwaway SQLite tracking DB: same SQLAlchemy store as the PostgreSQL one, but nothing reaches the real DB
    tracking_uri = f"sqlite:///{(tmp_path / 'mlflow.db').as_posix()}"
    artifact_root = (tmp_path / "mlartifacts").as_uri()
    monkeypatch.setattr(
        ts, "setup_mlflow", lambda: mlflow_logging.setup_mlflow("smoke-test", tracking_uri, artifact_root),
    )
    monkeypatch.setattr(ts, "get_dataloaders", lambda config: (
        make_loader(df_train, scaler, shuffle=True), make_loader(df_val, scaler),
    ))

    def build_components(config):
        model = make_model()
        return model, torch.optim.Adam(model.parameters(), lr=1e-2), LinearWeightedMSELoss()

    monkeypatch.setattr(ts, "build_training_components", build_components)
    class FakeScalerManager:  # predict() loads scalers from disk when none are passed
        def get_all_scalers(self):
            return {0: scaler}

    monkeypatch.setattr(predict, "ScalerManager", FakeScalerManager)

    yield tmp_path, tracking_uri
    mlflow.end_run()  # never leak an active run into other tests if the pipeline failed midway


def test_training_pipeline_end_to_end(isolated_pipeline):
    tmp_path, tracking_uri = isolated_pipeline
    config = ts.load_config(overrides={"training": {"num_epochs": 2, "patience": None, "seed": 0}})

    model, metrics = ts.training_pipeline(config)

    # Metrics are finite numbers
    for name in ("MAE", "RMSE", "R2", "sMAPE"):
        assert np.isfinite(metrics[name]), name

    # Local model files were written and the checkpoint loads back with the safe loader
    model_files = sorted(p.name for p in (tmp_path / "models").iterdir())
    assert len(model_files) == 2
    checkpoint_path = next((tmp_path / "models").glob("*_checkpoint.pth"))
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    assert set(checkpoint) >= {"model_state_dict", "optimizer_state_dict", "history", "best_val_loss"}

    # Prediction artifacts have the expected shape
    preds = np.load(tmp_path / "results" / "predictions.npy")
    assert preds.shape[1:] == (PRED, 2)

    # MLflow recorded params, metrics and artifacts in the run
    client = mlflow.tracking.MlflowClient(tracking_uri)
    (run,) = client.search_runs([client.get_experiment_by_name("smoke-test").experiment_id])
    assert run.data.params["training.num_epochs"] == "2"
    assert "MAE" in run.data.metrics
    artifact_dirs = {a.path for a in client.list_artifacts(run.info.run_id)}
    assert {"results", "scalers", "model_architecture.txt"} <= artifact_dirs

    # The logged MLflow model ("pt2" export, already in eval mode) loads back and gives the same output as the
    # trained model, for a batch of 8 although it was exported with a batch of 2 (dynamic batch dimension)
    mlflow.set_tracking_uri(tracking_uri)
    loaded = mlflow.pytorch.load_model(f"runs:/{run.info.run_id}/model", map_location="cpu")
    x, future, _, cluster_id = next(iter(make_loader(make_frame(20), MinMaxScaler().fit(make_frame(20).to_numpy()))))
    assert x.shape[0] == 8
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(loaded(x, future, cluster_id), model(x, future, cluster_id))


def test_resume_from_checkpoint(isolated_pipeline):
    """Training resumed from a saved checkpoint goes through torch.load + load_state_dict for model and optimizer."""
    tmp_path, _ = isolated_pipeline
    ts.training_pipeline(ts.load_config(overrides={"training": {"num_epochs": 1, "patience": None, "seed": 0}}))
    checkpoint_path = next((tmp_path / "models").glob("*_checkpoint.pth"))

    resume_config = ts.load_config(overrides={"training": {
        "num_epochs": 1, "patience": None, "seed": 0, "resume_from": str(checkpoint_path),
    }})
    _, metrics = ts.training_pipeline(resume_config)

    assert np.isfinite(metrics["MAE"])
