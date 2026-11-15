import copy
import logging
from typing import Any, Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import optuna
import torch
import torch.nn.functional as F
from sklearn.metrics import r2_score
from torch.utils.data import DataLoader
from tqdm.auto import tqdm

from src.const import DEVICE, PATIENCE
from src.dataset import batch_to_device
from src.mlflow_logging import log_metrics

logger = logging.getLogger(__name__)


def run_epoch(
    model: torch.nn.Module,
    dataloader: DataLoader,
    criterion: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    progress_desc: Optional[str] = None,
) -> Dict[str, float]:
    """One pass over the dataloader. Trains when an optimizer is given, otherwise evaluates.

    Pass `progress_desc` to show a per-batch progress bar (removed once the epoch finishes).
    """
    training = optimizer is not None
    model.train(training)

    total_loss = total_mae = 0.0
    outputs_all, targets_all = [], []

    batches = dataloader
    if progress_desc is not None:
        batches = tqdm(dataloader, desc=progress_desc, leave=False, mininterval=1.0)

    with torch.set_grad_enabled(training):
        for batch in batches:
            x, future, y, cluster_id = batch_to_device(batch, DEVICE)
            y = y.reshape(y.size(0), -1)

            outputs = model(x, future, cluster_id)
            loss = criterion(outputs, y)

            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
            else:
                outputs_all.append(outputs.cpu().numpy())
                targets_all.append(y.cpu().numpy())

            total_loss += loss.item()
            total_mae += F.l1_loss(outputs, y).item()

    results = {"loss": total_loss / len(dataloader), "mae": total_mae / len(dataloader)}
    if not training:
        results["r2"] = r2_score(np.concatenate(targets_all), np.concatenate(outputs_all))
    return results


def train_model(
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    num_epochs: int = 10,
    patience: Optional[int] = PATIENCE,
    log_to_mlflow: bool = True,
    trial: Optional[optuna.Trial] = None,
    show_progress: bool = False,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    """Train with early stopping; returns the model with the best validation weights and a checkpoint dict.

    With an Optuna `trial`, the validation loss is reported after every epoch (visible live in
    optuna-dashboard) and `optuna.TrialPruned` is raised when the study's pruner stops the trial.
    """
    history = {"train_loss": [], "train_mae": [], "val_loss": [], "val_mae": [], "val_r2": []}

    best_val_loss = float("inf")
    best_model_weights = None
    best_epoch = 0
    epochs_no_improve = 0

    for epoch in range(num_epochs):
        prefix = f"Epoch {epoch + 1}/{num_epochs}"
        train_results = run_epoch(
            model, train_dataloader, criterion, optimizer,
            progress_desc=f"{prefix} train" if show_progress else None,
        )
        val_results = run_epoch(
            model, val_dataloader, criterion,
            progress_desc=f"{prefix} val" if show_progress else None,
        )

        epoch_metrics = {
            "train_loss": train_results["loss"],
            "train_mae": train_results["mae"],
            "val_loss": val_results["loss"],
            "val_mae": val_results["mae"],
            "val_r2": val_results["r2"],
        }
        for name, value in epoch_metrics.items():
            history[name].append(value)

        logger.info(
            "Epoch [%d/%d] - Train Loss: %.4f, Train MAE: %.4f, Val Loss: %.4f, Val MAE: %.4f",
            epoch + 1, num_epochs, *(epoch_metrics[k] for k in ("train_loss", "train_mae", "val_loss", "val_mae")),
        )
        if log_to_mlflow:
            log_metrics(epoch_metrics, step=epoch)

        if val_results["loss"] < best_val_loss:
            best_val_loss = val_results["loss"]
            best_model_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if trial is not None:
            trial.report(val_results["loss"], step=epoch)
            if trial.should_prune():
                logger.info("Trial %d pruned at epoch %d (val loss %.4f)", trial.number, epoch + 1, val_results["loss"])
                raise optuna.TrialPruned()

        if patience and epochs_no_improve >= patience:
            logger.info("Early stopping triggered after %d epochs", epoch + 1)
            break

    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)
        logger.info("Best model from epoch %d with val loss: %.4f", best_epoch + 1, best_val_loss)

    checkpoint = {
        "epoch": epoch,
        "best_epoch": best_epoch,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "history": history,
        "best_val_loss": best_val_loss,
    }
    return model, checkpoint


def load_checkpoint_and_resume_training(
    checkpoint_path,
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader,
    additional_epochs: int,
    patience: Optional[int] = PATIENCE,
) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    return train_model(
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        num_epochs=additional_epochs,
        patience=patience,
    )


def plot_losses(history: Dict[str, list]) -> None:
    """Plot training curves from checkpoint["history"] (call from a notebook)."""
    _, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, metric, label in zip(axes, ("loss", "mae"), ("Loss", "MAE")):
        ax.plot(history[f"train_{metric}"], label=f"Train {label}")
        ax.plot(history[f"val_{metric}"], label=f"Validation {label}")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(label)
        ax.set_title(f"Training and Validation {label}")
        ax.legend()
    plt.show()
