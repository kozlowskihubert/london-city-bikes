import copy
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mlflow
import mlflow.pytorch
import torch
from mlflow.models import ModelSignature
from mlflow.types import Schema, TensorSpec

from src.const import MLFLOW_ARTIFACT_ROOT, MLFLOW_EXPERIMENT_NAME, MLFLOW_TRACKING_URI


def setup_mlflow(
    experiment_name: str = MLFLOW_EXPERIMENT_NAME,
    tracking_uri: str = MLFLOW_TRACKING_URI,
    artifact_root: str = MLFLOW_ARTIFACT_ROOT,
) -> None:
    """Point MLflow at the project's tracking database and create the experiment on first use.

    A new experiment stores its artifacts under artifact_root, independent of the current working dir
    (without it, a database backend without a tracking server defaults to ./mlruns in the cwd).
    """
    mlflow.set_tracking_uri(tracking_uri)
    if mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location=f"{artifact_root}/{experiment_name}")
    mlflow.set_experiment(experiment_name)


def log_model_architecture(model) -> None:
    mlflow.log_text(str(model), "model_architecture.txt")
    mlflow.log_params({
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
    })


def log_params(params: dict[str, Any]) -> None:
    mlflow.log_params(params)


def log_metrics(metrics: dict[str, float], step: int | None = None) -> None:
    mlflow.log_metrics({name: float(value) for name, value in metrics.items()}, step=step)


def _tensor_spec(tensor: torch.Tensor, name: str) -> TensorSpec:
    """Spec with a variable batch dimension (-1) and the example's other dimensions."""
    return TensorSpec(tensor.numpy().dtype, (-1, *tensor.shape[1:]), name=name)


def log_trained_model(
    model,
    input_example: Sequence[torch.Tensor],
    input_names: Sequence[str] = ("x", "future_features", "cluster_id"),
    name: str = "model",
) -> None:
    """Log the model in MLflow's "pt2" format (torch.export), traced with input_example.

    input_example is the model's positional inputs, e.g. (x, future_features, cluster_id), with a batch of
    at least 2 so the batch dimension is exported as dynamic. A CPU copy is exported, because an exported
    graph is tied to its device: a CUDA export would not load on a machine without a GPU.
    MLflow cannot infer a signature for several tensor inputs, so it is built here from the example.
    """
    cpu_model = copy.deepcopy(model).cpu().eval()
    cpu_example = tuple(tensor.detach().cpu() for tensor in input_example)
    with torch.no_grad():
        output = cpu_model(*cpu_example)

    signature = ModelSignature(
        inputs=Schema([_tensor_spec(t, n) for t, n in zip(cpu_example, input_names, strict=True)]),
        outputs=Schema([_tensor_spec(output, "prediction")]),
    )
    mlflow.pytorch.log_model(
        cpu_model, name=name, input_example=cpu_example, signature=signature, serialization_format="pt2",
    )


def log_artifacts(*paths: str | Path, artifact_path: str | None = None) -> None:
    """Log files and/or whole directories as run artifacts."""
    for path in map(Path, paths):
        if path.is_dir():
            mlflow.log_artifacts(str(path), artifact_path=artifact_path or path.name)
        else:
            mlflow.log_artifact(str(path), artifact_path=artifact_path)
