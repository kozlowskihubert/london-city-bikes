from datetime import date

import pytest

from src.database import build_select_query
from src.training_script import load_config


def test_default_periods_are_ordered_iso_strings():
    data = load_config()["data"]
    assert data["train_period"][1] <= data["val_period"][0]
    assert data["val_period"][1] <= data["test_period"][0]


def test_unquoted_yaml_dates_are_normalised_to_strings():
    config = load_config(overrides={"data": {"train_period": [date(2018, 1, 1), date(2021, 1, 1)]}})
    assert config["data"]["train_period"] == ["2018-01-01", "2021-01-01"]


@pytest.mark.parametrize("data, message", [
    ({"train_period": ["2022-01-01", "2022-01-01"]}, "start < end"),
    ({"val_period": ["2021-06-01", "2023-01-01"]}, "val_period starts"),
    ({"test_period": ["2022-12-01", "2024-01-01"]}, "test_period starts"),
    ({"train_years": [2019, 2020]}, "replaced by"),
])
def test_invalid_periods_raise(data, message):
    with pytest.raises(ValueError, match=message):
        load_config(overrides={"data": data})


def test_select_query_uses_half_open_period():
    query, params = build_select_query(period=["2022-01-01", "2023-01-01"], exclude_clusters=[3])
    text = repr(query)
    assert "interval >= %s AND interval < %s" in text and "cluster != ALL(%s)" in text
    assert params == [date(2022, 1, 1), date(2023, 1, 1), [3]]
