"""Integration tests against the real PostgreSQL from .env (read-only, except a temporary table).

Skipped when the database is unreachable. They cover the driver stack that unit tests mock away:
psycopg2 connection, polars.read_database with query parameters, COPY in load_polars_to_postgres,
and the SQLAlchemy URLs used by Optuna and MLflow (unit tests use throwaway SQLite for both).
"""
from contextlib import closing
from datetime import datetime

import mlflow
import optuna
import polars as pl
import psycopg2
import pytest

from src.const import DATASET_COLUMNS, MLFLOW_TRACKING_URI
from src.database import get_connection, load_data_from_postgres, load_polars_to_postgres
from src.training_script import get_optuna_storage

pytestmark = pytest.mark.integration

TEST_TABLE = "pytest_tmp_rides"


def _database_available() -> bool:
    try:
        with closing(get_connection()):
            return True
    except psycopg2.OperationalError:
        return False


if not _database_available():
    pytest.skip("PostgreSQL not reachable (see .env)", allow_module_level=True)


def test_load_one_day_of_the_split_period():
    df = load_data_from_postgres(period=["2022-01-01", "2022-01-02"], exclude_clusters=[1])

    assert set(DATASET_COLUMNS) <= set(df.columns)
    assert df["interval"].dtype == pl.Datetime
    assert df["interval"].min() >= datetime(2022, 1, 1)
    assert df["interval"].max() < datetime(2022, 1, 2)  # half-open period: end excluded
    assert 1 not in df["cluster"].unique().to_list()
    assert df.height == (df["cluster"].n_unique()) * 48  # 48 half-hour intervals per cluster


@pytest.fixture
def temp_table():
    with closing(get_connection()) as conn, conn, conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {TEST_TABLE}")
        cur.execute(f"CREATE TABLE {TEST_TABLE} (cluster INT, interval TIMESTAMP, starts DOUBLE PRECISION)")
    yield TEST_TABLE
    with closing(get_connection()) as conn, conn, conn.cursor() as cur:
        cur.execute(f"DROP TABLE IF EXISTS {TEST_TABLE}")


def test_copy_roundtrip(temp_table):
    df = pl.DataFrame({
        "cluster": [0, 1],
        "interval": [datetime(2022, 1, 1, 0, 0), datetime(2022, 1, 1, 0, 30)],
        "starts": [1.5, 2.0],
    })

    load_polars_to_postgres(df, table_name=temp_table)
    loaded = load_data_from_postgres(table_name=temp_table)

    assert loaded.sort("cluster").to_dicts() == df.to_dicts()


def test_optuna_storage_schema_is_compatible():
    """Fails if the URL's driver is missing or the stored schema needs `optuna storage upgrade`."""
    storage = get_optuna_storage()  # RDBStorage runs its schema compatibility check on creation
    assert storage.get_current_version() == storage.get_head_version()
    optuna.get_all_study_summaries(storage)  # existing studies are readable


def test_mlflow_tracking_database_is_reachable():
    """MLflow creates/upgrades its tables in its own database on first use, then can query them."""
    client = mlflow.tracking.MlflowClient(MLFLOW_TRACKING_URI)
    assert client.search_experiments() is not None
