import logging
import tempfile
from contextlib import closing
from datetime import date
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import polars as pl
import psycopg2
from psycopg2 import sql

from src.const import POSTGRES_AGGREGATED_TABLE, POSTGRES_PARAMS

logger = logging.getLogger(__name__)


def to_date(value: Union[str, date]) -> date:
    """Accept an ISO date string ('2022-01-01') or a date (PyYAML parses unquoted dates)."""
    return value if isinstance(value, date) else date.fromisoformat(value)


def get_connection(conn_params: Optional[Dict[str, Any]] = None):
    """Open a PostgreSQL connection. Use as `with closing(get_connection()) as conn:`."""
    return psycopg2.connect(**(conn_params or POSTGRES_PARAMS))


def build_select_query(
    period: Optional[Sequence[Union[str, date]]] = None,
    exclude_clusters: Optional[Iterable[int]] = None,
    table_name: str = POSTGRES_AGGREGATED_TABLE,
) -> Tuple[sql.Composed, List[Any]]:
    """SELECT for rows with start <= interval < end, optionally without some clusters."""
    query = sql.SQL("SELECT * FROM {} WHERE TRUE").format(sql.Identifier(table_name))
    params: List[Any] = []

    if period is not None:
        start, end = (to_date(value) for value in period)
        query += sql.SQL(" AND interval >= %s AND interval < %s")
        params.extend([start, end])

    if exclude_clusters is not None:
        query += sql.SQL(" AND cluster != ALL(%s)")
        params.append(list(exclude_clusters))

    query += sql.SQL(" ORDER BY cluster, interval")
    return query, params


def load_data_from_postgres(
    period: Optional[Sequence[Union[str, date]]] = None,
    exclude_clusters: Optional[Iterable[int]] = None,
    conn_params: Optional[Dict[str, Any]] = None,
    table_name: str = POSTGRES_AGGREGATED_TABLE,
) -> pl.DataFrame:
    """Load rows from a half-open date range [start, end), e.g. a split period from the config."""
    query, params = build_select_query(period, exclude_clusters, table_name)

    with closing(get_connection(conn_params)) as conn:
        return pl.read_database(
            query=query.as_string(conn),
            connection=conn,
            execute_options={"parameters": params},
        )


def load_polars_to_postgres(
    df: pl.DataFrame,
    table_name: str = POSTGRES_AGGREGATED_TABLE,
    conn_params: Optional[Dict[str, Any]] = None,
) -> None:
    """Append a Polars DataFrame to a PostgreSQL table using COPY (columns matched by name)."""
    copy_query = sql.SQL("COPY {} ({}) FROM STDIN WITH CSV HEADER").format(
        sql.Identifier(table_name),
        sql.SQL(", ").join(map(sql.Identifier, df.columns)),
    )

    with tempfile.TemporaryDirectory() as tmp_dir:
        csv_path = Path(tmp_dir) / "data.csv"
        df.write_csv(csv_path)

        with closing(get_connection(conn_params)) as conn:
            with conn, conn.cursor() as cursor, open(csv_path, "r") as f:
                logger.info("Loading %d rows into table '%s'", len(df), table_name)
                cursor.copy_expert(copy_query, f)

    logger.info("Loaded %d rows into table '%s'", len(df), table_name)
