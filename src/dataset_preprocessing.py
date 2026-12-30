"""
Bike hire data processing module for cleaning, standardizing, and aggregating ride data.
"""

import json
import logging
from datetime import datetime
from pathlib import Path

import polars as pl

from src.const import (
    INTERVAL_MINUTES,
    MAX_YEAR,
    MIN_YEAR,
    WEEKDAY_EVENING_RUSH,
    WEEKDAY_MORNING_RUSH,
    WEEKEND_RUSH,
)
from src.database import load_polars_to_postgres
from src.mappings import PROCESSED_DATA_COLUMN_MAPPING, RAW_DATA_COLUMN_MAPPING
from src.paths import (
    HOLIDAYS_DATA_PATH,
    NAME_MAPPING_PATH,
    PROCESSED_DATASET_DIR,
    STATION_LOCATIONS_PATH,
    WEATHER_DATA_PATH,
)

logger = logging.getLogger(__name__)

INTERVAL = f"{INTERVAL_MINUTES}m"
LONDON_TZ = "Europe/London"  # TfL timestamps are in local time

COLUMNS_TO_DROP = [
    'Bike Id', 'Bike model', 'Bike number', 'Rental Id',
    'Number', 'Total duration', 'Total duration (ms)',
    'Start station number', 'End station number',
]

REQUIRED_COLUMNS = ["End station", "Start station", "End Date", "Start Date"]

FINAL_COLUMNS = [
    "Start Date", "End Date", "Start station", "End station",
    "Start cluster", "End cluster", "Duration_Seconds"
]


def load_station_mappings() -> tuple[dict[str, str], dict[str, int]]:
    """Load station name mappings and cluster assignments."""
    with open(NAME_MAPPING_PATH) as f:
        station_name_mapping = json.load(f)

    station_locations_df = pl.read_csv(STATION_LOCATIONS_PATH)
    cluster_mapping = dict(zip(
        station_locations_df["canonical_name"].to_list(),
        station_locations_df["cluster_label"].to_list(),
        strict=True,
    ))

    return station_name_mapping, cluster_mapping


def standardize_columns(df: pl.LazyFrame) -> pl.LazyFrame:
    """Rename columns and drop unnecessary ones."""
    return df.rename(RAW_DATA_COLUMN_MAPPING, strict=False).drop(COLUMNS_TO_DROP, strict=False)


def clean_null_data(df: pl.LazyFrame) -> pl.LazyFrame:
    """Remove rows with null values in critical columns."""
    return df.drop_nulls(subset=REQUIRED_COLUMNS)


def map_station_names(df: pl.LazyFrame, name_mapping: dict[str, str]) -> pl.LazyFrame:
    return df.with_columns(
        pl.col("Start station").replace(name_mapping),
        pl.col("End station").replace(name_mapping),
    )


def assign_clusters(df: pl.LazyFrame, cluster_mapping: dict[str, int]) -> pl.LazyFrame:
    """Assign cluster labels to start and end stations, dropping rides with unknown stations."""
    return df.with_columns(
        pl.col("Start station").replace_strict(cluster_mapping, default=None).alias("Start cluster"),
        pl.col("End station").replace_strict(cluster_mapping, default=None).alias("End cluster"),
    ).drop_nulls(subset=["Start cluster", "End cluster"])


def parse_dates(df: pl.LazyFrame) -> pl.LazyFrame:
    """Parse date columns with multiple format support."""
    def parse_date_column(col_name: str) -> pl.Expr:
        return (
            pl.col(col_name)
            .str.strptime(pl.Datetime, "%d/%m/%Y %H:%M", strict=False)
            .fill_null(pl.col(col_name).str.strptime(pl.Datetime, "%Y-%m-%d %H:%M", strict=False))
        )

    return df.with_columns(
        parse_date_column("Start Date"),
        parse_date_column("End Date"),
    )


def calculate_duration(df: pl.LazyFrame) -> pl.LazyFrame:
    """Calculate ride duration in seconds."""
    return df.with_columns(
        (pl.col("End Date") - pl.col("Start Date")).dt.total_seconds().alias("Duration_Seconds")
    )


def filter_invalid_rides(df: pl.LazyFrame) -> pl.LazyFrame:
    """Remove rides with duration <= 60 seconds and same start/end station."""
    return df.filter(
        ~((pl.col("Duration_Seconds") <= 60) & (pl.col("End station") == pl.col("Start station")))
    )


def process_file(file_path: str | Path, name_mapping: dict[str, str],
                 cluster_mapping: dict[str, int]) -> pl.LazyFrame:
    """Process a single CSV file through the complete cleaning pipeline."""
    df = pl.scan_csv(file_path, ignore_errors=True)

    df = standardize_columns(df)
    df = clean_null_data(df)
    df = map_station_names(df, name_mapping)
    df = assign_clusters(df, cluster_mapping)
    df = parse_dates(df)
    df = calculate_duration(df)
    df = filter_invalid_rides(df)

    return df.select(FINAL_COLUMNS)


def count_rides(rides: pl.LazyFrame, side: str) -> pl.DataFrame:
    """Count ride starts or ends ('Start' / 'End') per cluster and time interval."""
    return (
        rides.select(
            pl.col(f"{side} cluster").alias("Cluster"),
            pl.col(f"{side} Date").dt.truncate(INTERVAL).alias("Interval"),
        )
        .group_by(["Cluster", "Interval"])
        .agg(pl.len().alias(f"{side}s"))
        .collect()
    )


def build_complete_grid(counts: list[pl.DataFrame]) -> pl.DataFrame:
    """All cluster x interval combinations spanning the observed time range, so empty intervals get 0 rides."""
    all_counts = pl.concat([df.select("Cluster", "Interval") for df in counts])
    clusters = all_counts.select(pl.col("Cluster").unique().sort())
    intervals = pl.datetime_range(
        all_counts["Interval"].min(), all_counts["Interval"].max(), interval=INTERVAL, eager=True
    ).alias("Interval")
    return clusters.join(intervals.to_frame(), how="cross")


def aggregate_counts(start_counts: list[pl.DataFrame], end_counts: list[pl.DataFrame]) -> pl.DataFrame:
    """Starts and ends per cluster and interval on a complete grid, empty intervals filled with 0.

    The grid spans the start times only: the files cover rides by start date, so returns of long hires
    that end after the last file would add intervals with no starts and almost no ends (and block the
    next append with primary key conflicts). Those few returns are dropped.
    """
    return (
        build_complete_grid(start_counts)
        .join(sum_counts(start_counts, "Starts"), on=["Cluster", "Interval"], how="left")
        .join(sum_counts(end_counts, "Ends"), on=["Cluster", "Interval"], how="left")
        .fill_null(0)
    )


def sum_counts(counts: list[pl.DataFrame], column: str) -> pl.DataFrame:
    """Combine per-file counts (rides can span file boundaries in the same interval)."""
    return pl.concat(counts).group_by(["Cluster", "Interval"]).agg(pl.col(column).sum())


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add time-based features to the dataframe."""
    return df.with_columns(
        pl.col("interval").dt.weekday().alias("DayOfWeek"),
        pl.col("interval").dt.hour().alias("HourOfDay"),
        pl.col("interval").dt.month().alias("Month"),
        pl.col("interval").dt.ordinal_day().alias("DayOfYear"),
    )


def add_peak_hour_indicator(df: pl.DataFrame) -> pl.DataFrame:
    """Add peak hour indicator based on time and day of week."""
    hour = pl.col("HourOfDay")
    day = pl.col("DayOfWeek")

    weekday_condition = (
        (hour.is_between(*WEEKDAY_MORNING_RUSH, closed="left")
         | hour.is_between(*WEEKDAY_EVENING_RUSH, closed="left"))
        & day.is_between(1, 5)
    )
    weekend_condition = hour.is_between(*WEEKEND_RUSH) & day.is_between(6, 7)

    return df.with_columns((weekday_condition | weekend_condition).cast(pl.Int8).alias("IsPeak"))


def weather_utc_to_london(df_weather: pl.DataFrame) -> pl.DataFrame:
    """Shift hourly UTC weather to London local time.

    There are two time changes a year need handling:
    - October (BST -> GMT): two UTC hours fall on the same local hour, their values are averaged,
    - March (GMT -> BST): one local hour does not exist, it is filled with the previous hour, so the
      grid stays at 24 hours per day.
    """
    return (
        df_weather
        .with_columns(
            pl.col("interval").dt.replace_time_zone("UTC").dt.convert_time_zone(LONDON_TZ).dt.replace_time_zone(None)
        )
        .group_by("interval", maintain_order=True).mean()
        .sort("interval")
        .upsample(time_column="interval", every="1h")
        .fill_null(strategy="forward")
    )


def load_and_prepare_weather_data() -> pl.DataFrame:
    """Load hourly UTC weather, convert it to London local time and duplicate each hour to both half-hours."""
    df_weather = weather_utc_to_london(
        pl.read_csv(WEATHER_DATA_PATH)
        .with_columns(pl.col("time").str.to_datetime().alias("interval"))
        .drop("time")
    )
    df_half_hour = df_weather.with_columns(pl.col("interval") + pl.duration(minutes=30))

    return (
        pl.concat([df_weather, df_half_hour])
        .sort("interval")
        .filter(pl.col("interval").dt.year().is_between(MIN_YEAR, MAX_YEAR))
    )


def load_holiday_data() -> pl.Series:
    """Load and prepare holiday data."""
    return pl.read_csv(HOLIDAYS_DATA_PATH)["Date"].str.to_date()


def add_holiday_indicator(df: pl.DataFrame, holiday_dates: pl.Series) -> pl.DataFrame:
    """Add holiday indicator to the dataframe."""
    return df.with_columns(
        pl.col("interval").dt.date().is_in(holiday_dates.implode()).cast(pl.Int8).alias("Holiday")
    )


def add_features(aggregated_df: pl.DataFrame) -> pl.DataFrame:
    """Add time, peak, weather and holiday features to aggregated ride data."""
    df = aggregated_df.sort(["cluster", "interval"])

    df = add_time_features(df)
    df = add_peak_hour_indicator(df)
    df = df.join(load_and_prepare_weather_data(), on="interval")
    df = add_holiday_indicator(df, load_holiday_data())

    return df.rename(PROCESSED_DATA_COLUMN_MAPPING, strict=False)


def aggregate_dataset_pipeline(
    csv_files: list[str | Path],
    parquet_dir: Path | None = PROCESSED_DATASET_DIR,
    should_load_to_postgres: bool = False,
) -> pl.DataFrame:
    """
    Process raw TfL CSV files into a feature-rich dataset of ride starts/ends per cluster and interval.

    Args:
        csv_files: List of CSV file paths to process
        parquet_dir: If provided, save the aggregated data as a timestamped Parquet file there
        should_load_to_postgres: If True, append the aggregated data to the PostgreSQL table

    Returns:
        Aggregated DataFrame with features
    """
    station_name_mapping, station_to_cluster_mapping = load_station_mappings()
    start_counts, end_counts = [], []

    for file_path in csv_files:
        logger.info("Processing %s", file_path)
        rides = process_file(file_path, station_name_mapping, station_to_cluster_mapping)
        start_counts.append(count_rides(rides, "Start"))
        end_counts.append(count_rides(rides, "End"))

    if not any(df.height for df in start_counts):
        logger.warning("No valid data processed.")
        return pl.DataFrame()

    aggregated_df = aggregate_counts(start_counts, end_counts).rename(PROCESSED_DATA_COLUMN_MAPPING, strict=False)
    aggregated_df = add_features(aggregated_df)

    if parquet_dir:
        parquet_dir = Path(parquet_dir)
        parquet_dir.mkdir(parents=True, exist_ok=True)
        parquet_path = parquet_dir / f"aggregated_rides_merged_{datetime.now():%Y%m%d_%H%M%S}.parquet"
        aggregated_df.write_parquet(parquet_path)
        logger.info("Aggregated data saved to Parquet at %s", parquet_path)

    if should_load_to_postgres:
        load_polars_to_postgres(aggregated_df)

    logger.info("Pipeline completed")
    return aggregated_df
