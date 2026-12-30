import optuna
import pytest

from src.training_script import check_study_config, config_from_trial, load_config


def make_study(tmp_path):
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    return optuna.create_study(storage=f"sqlite:///{tmp_path / 'study.db'}", direction="minimize")


def test_new_study_stores_config_and_accepts_same_config(tmp_path):
    study = make_study(tmp_path)
    config = load_config(overrides={"data": {"train_period": ("2019-01-01", "2021-01-01")}})
    check_study_config(study, config)
    assert study.user_attrs["config"]["data"]["train_period"] == ["2019-01-01", "2021-01-01"]

    # Non-defining keys (n_trials, timeout...) may change between resumes
    overrides = {"data": {"train_period": ["2019-01-01", "2021-01-01"]}, "tuning": {"n_trials": 50}}
    check_study_config(study, load_config(overrides=overrides))


def test_resume_with_different_defining_config_raises(tmp_path):
    study = make_study(tmp_path)
    check_study_config(study, load_config(overrides={"data": {"reduce_dataset_ratio": 0.2}}))
    with pytest.raises(ValueError, match="reduce_dataset_ratio"):
        check_study_config(study, load_config(overrides={"data": {"reduce_dataset_ratio": 0.5}}))


def test_config_from_trial_maps_params_epochs_and_seed(tmp_path):
    study = make_study(tmp_path)
    overrides = {"tuning": {"num_epochs": 7}, "data": {"val_period": ["2022-06-01", "2023-01-01"]}}
    check_study_config(study, load_config(overrides=overrides))

    def objective(trial):
        trial.suggest_categorical("batch_size", [128])
        trial.suggest_categorical("hidden_size", [64])
        trial.suggest_int("num_layers", 2, 2)
        trial.suggest_float("dropout", 0.3, 0.3)
        trial.suggest_float("learning_rate", 1e-4, 1e-4)
        trial.set_user_attr("seed", 42 + trial.number)
        return 1.0

    study.optimize(objective, n_trials=1)
    config = config_from_trial(study)

    assert config["data"]["batch_size"] == 128
    assert config["data"]["val_period"] == ["2022-06-01", "2023-01-01"]
    assert (config["model"]["hidden_size"], config["model"]["num_layers"], config["model"]["dropout"]) == (64, 2, 0.3)
    assert config["training"]["learning_rate"] == 1e-4
    assert config["training"]["num_epochs"] == 7
    assert config["training"]["seed"] == 42


def test_default_search_space_file_is_valid():
    from src.training_script import DEFAULT_CONFIG, load_search_space
    space = load_search_space(DEFAULT_CONFIG["tuning"]["search_space"])
    assert {"batch_size", "learning_rate"} <= set(space)
    assert isinstance(space["learning_rate"]["low"], float)


@pytest.mark.parametrize("space, message", [
    ({"num_epochs": {"type": "int", "low": 1, "high": 5}}, "not tunable"),
    ({"dropout": {"type": "uniform", "low": 0.0, "high": 0.5}}, "type must be"),
    ({"hidden_size": {"type": "categorical"}}, "missing"),
    ({"num_layers": {"type": "int", "low": 1, "high": 2, "choices": [1]}}, "unknown fields"),
    ({"learning_rate": {"type": "float", "low": "1e-6", "high": 1.0e-3}}, "is a string"),
])
def test_invalid_search_space_raises(space, message):
    from src.training_script import load_search_space
    with pytest.raises(ValueError, match=message):
        load_search_space(space)


def test_suggest_and_apply_params_write_into_config_sections(tmp_path):
    from src.training_script import apply_params, suggest_params
    space = {
        "batch_size": {"type": "categorical", "choices": [32]},
        "use_cluster_embedding": {"type": "categorical", "choices": [False]},
        "learning_rate": {"type": "float", "low": 1.0e-4, "high": 1.0e-4, "log": True},
    }
    trial = make_study(tmp_path).ask()
    config = apply_params(load_config(), suggest_params(trial, space))
    assert config["data"]["batch_size"] == 32
    assert config["model"]["use_cluster_embedding"] is False
    assert config["training"]["learning_rate"] == pytest.approx(1e-4)
