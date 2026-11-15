from pathlib import Path
from typing import Any, Dict, Optional, Union

import mlflow
import mlflow.pytorch

from src.const import MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI


def setup_mlflow(experiment_name: str = MLFLOW_EXPERIMENT_NAME, tracking_uri: str = MLFLOW_TRACKING_URI) -> None:
    """Point MLflow at the project-level tracking store (independent of the current working dir)."""
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)


def log_model_architecture(model) -> None:
    mlflow.log_text(str(model), "model_architecture.txt")
    mlflow.log_params({
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    })


def log_params(params: Dict[str, Any]) -> None:
    mlflow.log_params(params)


def log_metrics(metrics: Dict[str, float], step: Optional[int] = None) -> None:
    mlflow.log_metrics({name: float(value) for name, value in metrics.items()}, step=step)


def log_trained_model(model, artifact_path: str = "model") -> None:
    mlflow.pytorch.log_model(model, artifact_path)


def log_artifacts(*paths: Union[str, Path], artifact_path: Optional[str] = None) -> None:
    """Log files and/or whole directories as run artifacts."""
    for path in map(Path, paths):
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=artifact_path or path.name)
        else:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
