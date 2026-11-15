"""
Training entry point.

    python -m src.training_script --config configs/train.yaml          # train + evaluate on val
    python -m src.training_script --config configs/train.yaml --tune   # Optuna hyperparameter search
    python -m src.training_script --from-study "LSTM Hyperparameter Tuning"  # retrain the study's best trial
    python -m src.training_script --tune --search-space configs/search_space.yaml
"""
import argparse
import copy
import json
import logging
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import mlflow
import numpy as np
import optuna
import torch
import yaml
from torch.utils.data import DataLoader

from src.const import (
    BATCH_SIZE,
    DEVICE,
    DROPOUT,
    FUTURE_FEATURE_SIZE,
    HIDDEN_SIZE,
    INPUT_SIZE,
    LEARNING_RATE,
    NUM_EPOCHS,
    NUM_LAYERS,
    OUTPUT_SIZE,
    PATIENCE,
    POSTGRES_URL,
    PRED_LENGTH,
    REDUCE_DATASET_RATIO,
    TEST_PERIOD,
    TRAIN_PERIOD,
    USE_CLUSTER_EMBEDDING,
    VAL_PERIOD,
)
from src.database import to_date
from src.dataset import get_dataloader, get_dataset
from src.metrics import evaluate_predictions
from src.mlflow_logging import (
    log_artifacts,
    log_metrics,
    log_model_architecture,
    log_params,
    log_trained_model,
    setup_mlflow,
)
from src.model import LinearWeightedMSELoss, LSTMModel
from src.paths import (
    MODELS_DIR,
    PREDICTIONS_PATH,
    PROJECT_ROOT,
    RESULTS_DIR,
    SCALER_DIR,
    SEARCH_SPACE_PATH,
    TRUE_VALUES_PATH,
)
from src.predict import predict
from src.train import load_checkpoint_and_resume_training, train_model

logger = logging.getLogger(__name__)

SPLIT_NAMES = ("train", "val", "test")

DEFAULT_CONFIG: Dict[str, Dict[str, Any]] = {
    "data": {
        "train_period": list(TRAIN_PERIOD),   # [start, end) - same dates for every cluster
        "val_period": list(VAL_PERIOD),
        "test_period": list(TEST_PERIOD),     # held out: not read by training or tuning
        "exclude_clusters": None,
        "reduce_dataset_ratio": REDUCE_DATASET_RATIO,
        "batch_size": BATCH_SIZE,
        "num_workers": 0,
    },
    "model": {
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "use_cluster_embedding": USE_CLUSTER_EMBEDDING,
    },
    "training": {
        "learning_rate": LEARNING_RATE,
        "num_epochs": NUM_EPOCHS,
        "patience": PATIENCE,
        "resume_from": None,
        "seed": None,                 # set to make weight init and batch order reproducible
    },
    "tuning": {
        "study_name": "LSTM Hyperparameter Tuning",
        "search_space": SEARCH_SPACE_PATH.relative_to(PROJECT_ROOT).as_posix(),  # YAML path or inline dict
        "seed": 42,                  # sampler seed; trial n trains with torch seed `seed + n`
        "n_trials": 3,
        "timeout": 3600 * 2,
        "num_epochs": 30,
        "pruner_startup_trials": 2,   # trials that always run to the end before pruning kicks in
        "pruner_warmup_epochs": 3,    # epochs per trial before it can be pruned
        "show_progress": True,        # per-batch tqdm bars inside each epoch
        "max_retry": 2,               # re-runs of a trial whose process died (heartbeat lost)
    },
}

# Config values that define what a trial's objective value means. Resuming a study with different
# values would silently mix incomparable trials, so they are stored in the study and checked on resume.
STUDY_DEFINING_KEYS: Dict[str, Tuple[str, ...]] = {
    "data": ("train_period", "val_period", "exclude_clusters", "reduce_dataset_ratio"),
    "model": ("use_cluster_embedding",),
    "training": ("patience",),
    "tuning": ("num_epochs", "seed"),
}

# Config keys a search space may tune, by section. Other data keys would need the datasets reloaded
# per trial; training.num_epochs is the tuning budget (tuning.num_epochs).
TUNABLE_KEYS: Dict[str, Tuple[str, ...]] = {
    "data": ("batch_size",),
    "model": tuple(DEFAULT_CONFIG["model"]),
    "training": ("learning_rate", "patience"),
}
PARAM_SECTIONS: Dict[str, str] = {key: section for section, keys in TUNABLE_KEYS.items() for key in keys}

SEARCH_SPACE_FIELDS: Dict[str, Tuple[set, set]] = {  # type -> (required, optional) fields
    "categorical": ({"choices"}, set()),
    "int": ({"low", "high"}, {"step", "log"}),
    "float": ({"low", "high"}, {"step", "log"}),
}


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Dict[str, Any]]] = None) -> Dict[str, Dict[str, Any]]:
    """Defaults <- YAML file <- explicit overrides (section by section)."""
    config = copy.deepcopy(DEFAULT_CONFIG)
    sources = []
    if path:
        with open(path, "r", encoding="utf-8") as f:
            sources.append(yaml.safe_load(f) or {})
    if overrides:
        sources.append(overrides)

    for source in sources:
        for section, values in source.items():
            config.setdefault(section, {}).update(values or {})

    removed = {"train_years", "val_years"} & set(config["data"])
    if removed:
        raise ValueError(f"data.{'/'.join(sorted(removed))} were replaced by data.train_period / data.val_period "
                         "(half-open [start, end) dates, e.g. ['2018-01-01', '2021-01-01']).")
    for name in SPLIT_NAMES:
        config["data"][f"{name}_period"] = [to_date(value).isoformat() for value in config["data"][f"{name}_period"]]
    validate_split_periods(config["data"])
    return config


def validate_split_periods(data: Dict[str, Any]) -> None:
    """Each period must be non-empty, and train < val < test without overlaps."""
    periods = [(name, data[f"{name}_period"]) for name in SPLIT_NAMES]
    for name, (start, end) in periods:
        if start >= end:
            raise ValueError(f"data.{name}_period must have start < end, got {[start, end]}")
    for (prev_name, (_, prev_end)), (name, (start, _)) in zip(periods, periods[1:]):
        if start < prev_end:
            raise ValueError(f"data.{name}_period starts ({start}) before data.{prev_name}_period ends ({prev_end})")


def load_search_space(source: Union[str, Path, Dict[str, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
    """Load and validate a search space: a YAML path (relative to the project root) or an inline dict."""
    if isinstance(source, dict):
        space = copy.deepcopy(source)
    else:
        path = Path(source)
        path = path if path.is_absolute() else PROJECT_ROOT / path
        with open(path, "r", encoding="utf-8") as f:
            space = yaml.safe_load(f) or {}

    if not space:
        raise ValueError(f"Search space {source!r} is empty.")
    for name, spec in space.items():
        if name not in PARAM_SECTIONS:
            raise ValueError(f"Search space parameter {name!r} is not tunable; allowed: {sorted(PARAM_SECTIONS)}.")
        kind = (spec or {}).get("type")
        if kind not in SEARCH_SPACE_FIELDS:
            raise ValueError(f"Search space parameter {name!r}: type must be one of {sorted(SEARCH_SPACE_FIELDS)}, got {kind!r}.")
        required, optional = SEARCH_SPACE_FIELDS[kind]
        fields = set(spec) - {"type"}
        if missing := required - fields:
            raise ValueError(f"Search space parameter {name!r} ({kind}) is missing {sorted(missing)}.")
        if unknown := fields - required - optional:
            raise ValueError(f"Search space parameter {name!r} ({kind}) has unknown fields {sorted(unknown)}.")
        if kind == "float":
            for bound in ("low", "high"):
                if isinstance(spec[bound], str):
                    raise ValueError(f"Search space parameter {name!r}: {bound}={spec[bound]!r} is a string; "
                                     "write YAML floats with a dot, e.g. 1.0e-6.")
    return space


def suggest_params(trial: optuna.Trial, search_space: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    """Ask the trial for a value of every parameter in the search space."""
    params = {}
    for name, spec in search_space.items():
        kind = spec["type"]
        if kind == "categorical":
            params[name] = trial.suggest_categorical(name, spec["choices"])
        elif kind == "int":
            params[name] = trial.suggest_int(name, spec["low"], spec["high"],
                                             step=spec.get("step", 1), log=spec.get("log", False))
        else:
            params[name] = trial.suggest_float(name, float(spec["low"]), float(spec["high"]),
                                               step=spec.get("step"), log=spec.get("log", False))
    return params


def apply_params(config: Dict[str, Dict[str, Any]], params: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    """Copy of `config` with tuned parameters written into their sections."""
    config = copy.deepcopy(config)
    for name, value in params.items():
        config[PARAM_SECTIONS[name]][name] = value
    return config


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy and PyTorch (CPU + CUDA); covers weight init and DataLoader shuffling."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_json(value: Any) -> Any:
    """Normalise to what a JSON round trip gives back (tuples -> lists), as stored in Optuna user attrs."""
    return json.loads(json.dumps(value, default=str))


def _study_defining_values(config: Dict[str, Dict[str, Any]]) -> Dict[str, Any]:
    return _to_json({f"{section}.{key}": config.get(section, {}).get(key)
                     for section, keys in STUDY_DEFINING_KEYS.items() for key in keys})


def check_study_config(study: optuna.Study, config: Dict[str, Dict[str, Any]]) -> None:
    """Store the config in a new study; on resume, refuse a config that changes what trials measure."""
    stored = study.user_attrs.get("config")
    if stored is None:
        if study.trials:
            logger.warning("Study %r has no stored config (created before configs were saved); "
                           "storing the current one without a compatibility check", study.study_name)
        study.set_user_attr("config", _to_json(config))
        return

    stored_space, current_space = stored.get("tuning", {}).get("search_space"), _to_json(config["tuning"]["search_space"])
    if isinstance(stored_space, dict) and stored_space != current_space:
        logger.warning("Search space differs from the one study %r was created with; new trials sample from "
                       "the current one (stored: %s)", study.study_name, stored_space)

    stored_values, current_values = _study_defining_values(stored), _study_defining_values(config)
    diff = {key: (stored_values[key], current_values[key])
            for key in stored_values if stored_values[key] != current_values[key]}
    if diff:
        details = ", ".join(f"{key}: study={old!r} config={new!r}" for key, (old, new) in diff.items())
        raise ValueError(
            f"Study {study.study_name!r} was created with a different config ({details}). "
            "Restore these values or set a new tuning.study_name."
        )


def get_optuna_storage(url: str = POSTGRES_URL, max_retry: int = 2) -> optuna.storages.RDBStorage:
    """RDB storage with heartbeats: a trial whose process died (e.g. preempted cloud VM) is marked FAIL
    by the next optimize() call instead of staying RUNNING forever, and re-run up to `max_retry` times."""
    return optuna.storages.RDBStorage(
        url,
        heartbeat_interval=60,
        grace_period=180,
        failed_trial_callback=optuna.storages.RetryFailedTrialCallback(max_retry=max_retry),
    )


def load_tuning_study(study_name: str, storage: Optional[str] = None) -> optuna.Study:
    """Load an existing study (trials, params, per-epoch values, stored config) from PostgreSQL."""
    return optuna.load_study(study_name=study_name, storage=storage or POSTGRES_URL)


def config_from_trial(study: optuna.Study, trial: Optional[optuna.trial.FrozenTrial] = None) -> Dict[str, Dict[str, Any]]:
    """Training config that reproduces a trial (default: the best one) with `training_pipeline`.

    Uses the config stored in the study, the trial's hyperparameters, its epoch budget and its seed.
    """
    trial = trial or study.best_trial
    stored = study.user_attrs.get("config")
    if stored is None:
        raise ValueError(f"Study {study.study_name!r} has no stored config; cannot rebuild the training config.")

    config = apply_params(load_config(overrides=stored), trial.params)
    config["training"].update(
        num_epochs=config["tuning"]["num_epochs"],
        seed=trial.user_attrs.get("seed"),
        resume_from=None,
    )
    return config


def build_model(
    hidden_size: int = HIDDEN_SIZE,
    num_layers: int = NUM_LAYERS,
    dropout: float = DROPOUT,
    use_cluster_embedding: bool = USE_CLUSTER_EMBEDDING,
) -> LSTMModel:
    return LSTMModel(
        input_size=INPUT_SIZE,
        hidden_size=hidden_size,
        future_feature_size=FUTURE_FEATURE_SIZE,
        output_size=OUTPUT_SIZE,
        pred_length=PRED_LENGTH,
        num_layers=num_layers,
        dropout=dropout,
        use_cluster_embedding=use_cluster_embedding,
    ).to(DEVICE)


def build_training_components(config: Dict[str, Dict[str, Any]]) -> Tuple[LSTMModel, torch.optim.Optimizer, torch.nn.Module]:
    model = build_model(**config["model"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["training"]["learning_rate"])
    criterion = LinearWeightedMSELoss()
    return model, optimizer, criterion


def get_dataloaders(config: Dict[str, Dict[str, Any]]) -> Tuple[DataLoader, DataLoader]:
    data = config["data"]
    common = {
        "exclude_clusters": data["exclude_clusters"],
        "batch_size": data["batch_size"],
        "reduce_dataset_ratio": data["reduce_dataset_ratio"],
        "num_workers": data["num_workers"],
    }
    train_dataloader = get_dataloader(data["train_period"], shuffle=True, **common)
    val_dataloader = get_dataloader(data["val_period"], **common)
    return train_dataloader, val_dataloader


def save_model(model: torch.nn.Module, checkpoint: Dict[str, Any], run_name: str) -> Tuple[str, str]:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{run_name}_model_state_dict.pth"
    checkpoint_path = MODELS_DIR / f"{run_name}_checkpoint.pth"
    torch.save(model.state_dict(), model_path)
    torch.save(checkpoint, checkpoint_path)
    return str(model_path), str(checkpoint_path)


def evaluate_and_log(model: torch.nn.Module, val_dataloader: DataLoader) -> Tuple[np.ndarray, np.ndarray, Dict[str, float]]:
    """Predict on the validation set, log metrics and save predictions as run artifacts."""
    preds, true_vals, metadata = predict(model, val_dataloader)
    metrics = evaluate_predictions(true_vals, preds, metadata)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    np.save(TRUE_VALUES_PATH, true_vals)
    np.save(PREDICTIONS_PATH, preds)
    log_artifacts(TRUE_VALUES_PATH, PREDICTIONS_PATH, artifact_path="results")
    return preds, true_vals, metrics


def training_pipeline(config: Dict[str, Dict[str, Any]]) -> Tuple[LSTMModel, Dict[str, float]]:
    training = config["training"]
    run_name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    logger.info("Using device: %s", DEVICE)

    train_dataloader, val_dataloader = get_dataloaders(config)
    if training.get("seed") is not None:
        seed_everything(training["seed"])
    model, optimizer, criterion = build_training_components(config)

    setup_mlflow()
    with mlflow.start_run(run_name=run_name):
        log_params({f"{section}.{key}": value for section in ("data", "model", "training")
                    for key, value in config[section].items()})
        log_params({"criterion": type(criterion).__name__, "optimizer": type(optimizer).__name__})
        log_model_architecture(model)

        train_kwargs = dict(
            model=model, criterion=criterion, optimizer=optimizer,
            train_dataloader=train_dataloader, val_dataloader=val_dataloader,
            patience=training["patience"],
        )
        if training["resume_from"]:
            logger.info("Continue training from checkpoint %s", training["resume_from"])
            model, checkpoint = load_checkpoint_and_resume_training(
                training["resume_from"], additional_epochs=training["num_epochs"], **train_kwargs
            )
        else:
            model, checkpoint = train_model(num_epochs=training["num_epochs"], **train_kwargs)

        save_model(model, checkpoint, run_name)
        log_trained_model(model)
        log_artifacts(SCALER_DIR, artifact_path="scalers")

        _, _, metrics = evaluate_and_log(model, val_dataloader)

    logger.info(
        "Metrics: MAE: %.4f, RMSE: %.4f, R2: %.4f, sMAPE: %.4f%%",
        metrics["MAE"], metrics["RMSE"], metrics["R2"], metrics["sMAPE"],
    )
    return model, metrics


def hyperparameter_tuning_pipeline(config: Dict[str, Dict[str, Any]]) -> optuna.Study:
    # Resolve the search space file so the study stores the actual ranges, not just a path
    config = copy.deepcopy(config)
    config["tuning"]["search_space"] = search_space = load_search_space(config["tuning"]["search_space"])
    data, tuning = config["data"], config["tuning"]
    logger.info("Search space: %s", search_space)

    # Load the data once; only the DataLoader (batch size) changes between trials
    datasets = {
        split: get_dataset(data[f"{split}_period"], exclude_clusters=data["exclude_clusters"],
                           reduce_dataset_ratio=data["reduce_dataset_ratio"])
        for split in ("train", "val")
    }

    def objective(trial: optuna.Trial) -> float:
        # Parameters come from the search space YAML; everything else from the training config
        trial_config = apply_params(config, suggest_params(trial, search_space))
        batch_size = trial_config["data"]["batch_size"]

        # Same seeding order as training_pipeline, so config_from_trial() can reproduce this trial
        trial_seed = tuning["seed"] + trial.number
        trial.set_user_attr("seed", trial_seed)
        seed_everything(trial_seed)
        model = build_model(**trial_config["model"])
        optimizer = torch.optim.Adam(model.parameters(), lr=trial_config["training"]["learning_rate"])
        logger.info("Trial %d started with params %s (seed %d)", trial.number, trial.params, trial_seed)

        # One nested MLflow run per trial -> live per-epoch curves, comparable in the MLflow UI.
        # A pruned trial is caught inside the run so it ends as FINISHED (tagged PRUNED), not FAILED.
        pruned = False
        with mlflow.start_run(run_name=f"trial_{trial.number}", nested=True):
            mlflow.set_tags({"optuna.study": study.study_name, "optuna.trial": trial.number})
            log_params(trial.params | {"seed": trial_seed})
            log_model_architecture(model)
            try:
                _, checkpoint = train_model(
                    train_dataloader=DataLoader(datasets["train"], batch_size=batch_size, shuffle=True),
                    val_dataloader=DataLoader(datasets["val"], batch_size=batch_size),
                    model=model,
                    criterion=LinearWeightedMSELoss(),
                    optimizer=optimizer,
                    num_epochs=tuning["num_epochs"],
                    patience=trial_config["training"]["patience"],
                    log_to_mlflow=True,
                    trial=trial,
                    show_progress=tuning["show_progress"],
                )
            except optuna.TrialPruned:
                pruned = True
                mlflow.set_tag("optuna.state", "PRUNED")
            else:
                mlflow.set_tag("optuna.state", "COMPLETE")
                log_metrics({"best_val_loss": checkpoint["best_val_loss"], "best_epoch": checkpoint["best_epoch"] + 1})

        if pruned:
            raise optuna.TrialPruned()
        return checkpoint["best_val_loss"]

    study = optuna.create_study(
        study_name=tuning["study_name"],
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=tuning["seed"]),
        pruner=optuna.pruners.MedianPruner(
            n_startup_trials=tuning["pruner_startup_trials"],
            n_warmup_steps=tuning["pruner_warmup_epochs"],
        ),
        storage=get_optuna_storage(POSTGRES_URL, max_retry=tuning["max_retry"]),
        load_if_exists=True,
    )
    check_study_config(study, config)

    setup_mlflow()
    with mlflow.start_run(run_name=f"tuning_{datetime.now():%Y-%m-%d_%H-%M-%S}"):
        mlflow.set_tag("optuna.study", study.study_name)
        log_params({f"{section}.{key}": value for section in ("data", "tuning")
                    for key, value in config[section].items() if key != "search_space"})
        mlflow.log_dict(search_space, "search_space.yaml")
        study.optimize(objective, n_trials=tuning["n_trials"], timeout=tuning["timeout"])

        completed = study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.COMPLETE,))
        if completed:
            log_params({f"best.{key}": value for key, value in study.best_params.items()})
            log_metrics({"best_val_loss": study.best_value, "best_trial": study.best_trial.number})
        log_metrics({
            "n_trials_complete": len(completed),
            "n_trials_pruned": len(study.get_trials(deepcopy=False, states=(optuna.trial.TrialState.PRUNED,))),
        })

    if completed:
        logger.info("Best trial #%d: value=%.5f params=%s",
                    study.best_trial.number, study.best_trial.value, study.best_trial.params)
    else:
        logger.warning("No trial completed in study %r", study.study_name)
    return study


def main() -> None:
    parser = argparse.ArgumentParser(description="Train or tune the London City Bikes demand model.")
    parser.add_argument("--config", default="configs/train.yaml", help="Path to the YAML config.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tune", action="store_true", help="Run Optuna hyperparameter tuning instead of training.")
    parser.add_argument("--search-space", help="Search space YAML for --tune (default: tuning.search_space in the config).")
    mode.add_argument("--from-study", metavar="STUDY_NAME",
                      help="Retrain the best trial of a stored Optuna study (its stored config, params and seed).")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    if args.from_study:
        study = load_tuning_study(args.from_study)
        logger.info("Retraining best trial #%d of %r (value %.5f)",
                    study.best_trial.number, study.study_name, study.best_value)
        training_pipeline(config_from_trial(study))
        return

    config = load_config(args.config)
    if args.search_space:
        config["tuning"]["search_space"] = args.search_space
    if args.tune:
        hyperparameter_tuning_pipeline(config)
    else:
        training_pipeline(config)


if __name__ == "__main__":
    main()
