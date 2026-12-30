import polars as pl

from src import dataset


class IdentityScaler:
    def transform(self, x):
        return x


def test_time_series_dataset_getitem(monkeypatch):
    monkeypatch.setattr(dataset, "SEQ_LENGTH", 2)
    monkeypatch.setattr(dataset, "PRED_LENGTH", 1)

    df = pl.DataFrame({col: list(range(4)) for col in dataset.DATASET_COLUMNS})
    ds = dataset.TimeSeriesDataset({0: df}, {0: IdentityScaler()}, reduce_dataset_ratio=1.0)

    assert len(ds) == 2  # 4 rows - 2 history - 1 horizon + 1
    x, future_feature, y, cluster_id = ds[0]
    assert x.shape == (2, len(dataset.DATASET_COLUMNS))
    assert future_feature.shape == (1, len(dataset.DATASET_COLUMNS) - 2)
    assert y.shape == (1, 2)
    assert y[0, 0].item() == 2  # target taken right after the history window
    assert cluster_id.item() == 0


def test_reduce_dataset_ratio_limits_samples(monkeypatch):
    monkeypatch.setattr(dataset, "SEQ_LENGTH", 2)
    monkeypatch.setattr(dataset, "PRED_LENGTH", 1)

    df = pl.DataFrame({col: list(range(12)) for col in dataset.DATASET_COLUMNS})
    ds = dataset.TimeSeriesDataset({0: df}, {0: IdentityScaler()}, reduce_dataset_ratio=0.5)

    assert len(ds) == 5  # int(10 windows * 0.5)


def test_group_by_cluster():
    df = pl.DataFrame({"cluster": [0.0, 1.0, 0.0], "starts": [1, 2, 3]})
    groups = dataset.group_by_cluster(df)

    assert set(groups) == {0.0, 1.0}
    assert groups[0.0]["starts"].to_list() == [1, 3]
