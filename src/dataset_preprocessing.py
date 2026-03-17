"""
Bike hire data processing module for cleaning, standardizing, and aggregating ride data.
"""

import json
import os
from datetime import timedelta, datetime

from typing import Dict, List, Set, Tuple, Optional, Any
import psycopg2
import io
import tempfile
import polars as pl

# TODO dane pogodowe, i podobne przechowywać w bazie danych
from src.paths import (
    NAME_MAPPING_PATH,
    STATION_LOCATIONS_PATH,
    WEATHER_DATA_PATH,
    HOLIDAYS_DATA_PATH,
    PROCESSED_DATASET_DIR,
    AGGREGATED_RIDES_DATA_PATH,
)

from src.const import (
    INTERVAL_MINUTES,
    MIN_YEAR,
    MAX_YEAR,
    WEEKDAY_MORNING_RUSH,
    WEEKDAY_EVENING_RUSH,
    WEEKEND_RUSH, 
    POSTGRES_AGGREGATED_TABLE,
    POSTGRES_PARAMS
)

from src.mappings import (
    RAW_DATA_COLUMN_MAPPING,
    PROCESSED_DATA_COLUMN_MAPPING
)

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

def load_station_mappings() -> Tuple[Dict[str, str], Dict[str, str]]:
    """Load station name mappings and cluster assignments."""
    with open(NAME_MAPPING_PATH, "r") as f:
        station_name_mapping = json.load(f)
    
    station_locations_df = pl.read_csv(STATION_LOCATIONS_PATH)
    cluster_mapping = dict(zip(
        station_locations_df["canonical_name"].to_list(),
        station_locations_df["cluster_label"].to_list()
    ))
    
    return station_name_mapping, cluster_mapping


def standardize_columns(df: pl.DataFrame) -> pl.DataFrame:
    """Rename columns and drop unnecessary ones."""
    df = df.rename(RAW_DATA_COLUMN_MAPPING, strict=False)
    existing_cols = set(df.collect_schema().names())
    cols_to_drop = [col for col in COLUMNS_TO_DROP if col in existing_cols]
    df = df.drop(cols_to_drop)
    return df


def clean_null_data(df: pl.DataFrame) -> Tuple[pl.DataFrame, int]:
    """Remove rows with null values in critical columns."""
    df_clean = df.drop_nulls(subset=REQUIRED_COLUMNS)
    return df_clean


def map_station_names(df: pl.DataFrame, name_mapping: Dict[str, str]) -> pl.DataFrame:
    return df.with_columns([
        pl.col("Start station").replace(name_mapping).alias("Start station"),
        pl.col("End station").replace(name_mapping).alias("End station")
    ])


def assign_clusters(df: pl.DataFrame, cluster_mapping: Dict[str, str]) -> pl.DataFrame:
    """Assign cluster labels to start and end stations."""
    df = df.with_columns([
        pl.when(pl.col("Start station").is_in(cluster_mapping.keys()))
        .then(pl.col("Start station").replace(cluster_mapping))
        .otherwise(None)
        .alias("Start cluster"),
        pl.when(pl.col("End station").is_in(cluster_mapping.keys()))
        .then(pl.col("End station").replace(cluster_mapping))
        .otherwise(None)
        .alias("End cluster")
    ])

    return df.filter(
        pl.col("Start cluster").is_not_null() & 
        pl.col("End cluster").is_not_null()
    )


def parse_dates(df: pl.DataFrame) -> pl.DataFrame:
    """Parse date columns with multiple format support."""
    def parse_date_column(col_name: str):
        return (
            pl.col(col_name)
            .str.strptime(pl.Datetime, "%d/%m/%Y %H:%M", strict=False)
            .fill_null(pl.col(col_name).str.strptime(pl.Datetime, "%Y-%m-%d %H:%M", strict=False))
        )
    
    return df.with_columns([
        parse_date_column("Start Date").alias("Start Date"),
        parse_date_column("End Date").alias("End Date")
    ])


def calculate_duration(df: pl.DataFrame) -> pl.DataFrame:
    """Calculate ride duration in seconds."""
    return df.with_columns([
        (pl.col("End Date").dt.timestamp() - pl.col("Start Date").dt.timestamp())
        .alias("Duration_Seconds")
    ])


def filter_invalid_rides(df: pl.DataFrame) -> Tuple[pl.DataFrame, int]:
    """Remove rides with duration <= 60 seconds and same start/end station."""
    df_filtered = df.filter(
        ~((pl.col("Duration_Seconds") <= 60) & (pl.col("End station") == pl.col("Start station")))
    )
    return df_filtered


def log_processing_stats(filename: str, initial_rows: int, null_drops: int, 
                        filter_drops: int, final_rows: int) -> None:
    """Log processing statistics for a file."""
    total_dropped = initial_rows - final_rows
    drop_percentage = total_dropped / initial_rows * 100 if initial_rows > 0 else 0
    
    print(f"Processing {filename}...")
    print(f"  Rows processed: {initial_rows}")
    print(f"  Rows dropped (nulls): {null_drops}")
    print(f"  Rows dropped (short trips): {filter_drops}")
    print(f"  Total rows dropped: {total_dropped} ({drop_percentage:.2f}%)")
    print(f"  Rows retained: {final_rows}")


def process_file(file_path: str, name_mapping: Dict[str, str], 
                cluster_mapping: Dict[str, str]) -> pl.DataFrame:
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


def collect_unique_clusters(df: pl.DataFrame) -> Set[str]:
    """Extract unique cluster labels from dataframe."""
    clusters = set()
    if "Start cluster" in df.columns and "End cluster" in df.columns:
        start_clusters = [c for c in df["Start cluster"].unique().to_list() if c is not None]
        end_clusters = [c for c in df["End cluster"].unique().to_list() if c is not None]
        clusters.update(start_clusters)
        clusters.update(end_clusters)
    return clusters


def generate_time_intervals(start_date, end_date, interval_minutes: int = INTERVAL_MINUTES) -> List:
    """Generate all possible time intervals within the date range."""
    intervals = []
    current_date = start_date
    while current_date <= end_date:
        intervals.append(current_date)
        current_date += timedelta(minutes=interval_minutes)
    return intervals


def create_ride_aggregations(df: pl.DataFrame) -> Tuple[pl.DataFrame, pl.DataFrame]:
    """Create separate aggregations for ride starts and ends."""
    df = df.with_columns([
        pl.col("Start Date").dt.truncate("30m").alias("Start Interval"),
        pl.col("End Date").dt.truncate("30m").alias("End Interval")
    ])
    
    start_df = (df.select(["Start cluster", "Start Interval"])
                 .rename({"Start cluster": "Cluster", "Start Interval": "Interval"}))
    
    end_df = (df.select(["End cluster", "End Interval"])
               .rename({"End cluster": "Cluster", "End Interval": "Interval"}))
    
    start_counts = start_df.group_by(["Cluster", "Interval"]).agg(pl.len().alias("Starts"))
    end_counts = end_df.group_by(["Cluster", "Interval"]).agg(pl.len().alias("Ends"))
    
    return start_counts, end_counts


def create_complete_time_series(clusters: List[str], intervals: List) -> pl.DataFrame:
    """Create a complete time series with all cluster-interval combinations."""
    combinations = [
        {"Cluster": cluster, "Interval": interval}
        for cluster in clusters
        for interval in intervals
    ]
    return pl.DataFrame(combinations)


def aggregate_rides_by_cluster(df: pl.DataFrame, all_clusters: List[str], 
                              all_intervals: List) -> pl.DataFrame:
    """Aggregate ride data into 30-minute intervals by cluster."""
    start_counts, end_counts = create_ride_aggregations(df)
    base_df = create_complete_time_series(all_clusters, all_intervals)
    
    result_df = (base_df
                 .join(start_counts, on=["Cluster", "Interval"], how="left")
                 .join(end_counts, on=["Cluster", "Interval"], how="left")
                 .fill_null(0))
    
    return result_df


def find_date_range(dataframes: List[pl.DataFrame]) -> Tuple[Optional[Any], Optional[Any]]:
    """Find the overall date range across all dataframes."""
    min_date = max_date = None
    
    for df in dataframes:
        if df.height == 0 or "Start Date" not in df.columns:
            continue
            
        current_min = df["Start Date"].min()
        current_max = df["End Date"].max()
        
        if min_date is None or current_min < min_date:
            min_date = current_min
        if max_date is None or current_max > max_date:
            max_date = current_max
    
    return min_date, max_date


def save_to_csv(df: pl.DataFrame) -> None:
    """Save the final aggregated results to CSV."""
    os.makedirs(PROCESSED_DATASET_DIR, exist_ok=True)
    df.write_csv(AGGREGATED_RIDES_DATA_PATH)
    print(f"Aggregated data saved to {AGGREGATED_RIDES_DATA_PATH}")


def add_time_features(df: pl.DataFrame) -> pl.DataFrame:
    """Add time-based features to the dataframe."""
    return df.with_columns([
        pl.col("interval").dt.weekday().alias("DayOfWeek"),
        pl.col("interval").dt.hour().alias("HourOfDay"),
        pl.col("interval").dt.month().alias("Month"),
        pl.col("interval").dt.ordinal_day().alias("DayOfYear")
    ])


def add_peak_hour_indicator(df: pl.DataFrame) -> pl.DataFrame:
    """Add peak hour indicator based on time and day of week."""
    weekday_condition = (
        (((pl.col("HourOfDay") >= WEEKDAY_MORNING_RUSH[0]) & 
          (pl.col("HourOfDay") < WEEKDAY_MORNING_RUSH[1])) |
         ((pl.col("HourOfDay") >= WEEKDAY_EVENING_RUSH[0]) & 
          (pl.col("HourOfDay") < WEEKDAY_EVENING_RUSH[1]))) &
        ((pl.col("DayOfWeek") >= 1) & (pl.col("DayOfWeek") <= 5))
    )
    
    weekend_condition = (
        ((pl.col("HourOfDay") >= WEEKEND_RUSH[0]) & 
         (pl.col("HourOfDay") <= WEEKEND_RUSH[1])) &
        ((pl.col("DayOfWeek") >= 6) & (pl.col("DayOfWeek") <= 7))
    )
    
    return df.with_columns(
        (weekday_condition | weekend_condition).cast(pl.Int8).alias("IsPeak")
    )

def load_and_prepare_weather_data() -> pl.DataFrame:
    """Load and prepare weather data with proper time intervals."""
    df_weather = pl.read_csv(WEATHER_DATA_PATH)
    
    df_weather = df_weather.with_columns(
        pl.col("time").str.to_datetime().alias("interval")
    ).drop(["time"])
    
    # Create 30-minute offset data
    df_half_hour = df_weather.with_columns(
        (pl.col("interval") + pl.duration(minutes=30)).alias("interval")
    )
    
    # Combine and filter by year range
    df_weather_combined = (
        pl.concat([df_weather, df_half_hour])
        .sort("interval")
        .filter(
            (pl.col("interval").dt.year() >= MIN_YEAR) & 
            (pl.col("interval").dt.year() <= MAX_YEAR)
        )
    )
    
    return df_weather_combined


def load_holiday_data() -> pl.Series:
    """Load and prepare holiday data."""
    df_holidays = pl.read_csv(HOLIDAYS_DATA_PATH)
    return df_holidays.with_columns(
        pl.col("Date").str.to_date().alias("Date")
    )["Date"]


def add_holiday_indicator(df: pl.DataFrame, holiday_dates: pl.Series) -> pl.DataFrame:
    """Add holiday indicator to the dataframe."""
    return df.with_columns(
        (df["interval"].dt.date().is_in(holiday_dates))
        .cast(pl.Int8)
        .alias("Holiday")
    )

def add_features(aggregated_df: pl.DataFrame) -> pl.DataFrame:
    """
    Merge aggregated ride data with weather and holiday information.
    
    Args:
        aggregated_df: Aggregated ride data DataFrame
        
    Returns:
        Enhanced DataFrame with weather, holiday, and time features
    """
    df = aggregated_df.sort(["cluster", "interval"])

    df = add_time_features(df)
    df = add_peak_hour_indicator(df)

    weather_data = load_and_prepare_weather_data()
    df = df.join(weather_data, on="interval")
    
    holiday_dates = load_holiday_data()
    df = add_holiday_indicator(df, holiday_dates)
    
    df = df.rename(PROCESSED_DATA_COLUMN_MAPPING, strict=False)

    return df


def aggregate_dataset_pipeline(csv_files: List[str], return_combined: bool = False,
                     parquet_dir: Optional[str] = PROCESSED_DATASET_DIR,
                     should_load_to_postgres: bool = False) -> Tuple[pl.DataFrame, Optional[pl.DataFrame]]:
    """
    Main pipeline function to process multiple CSV files and aggregate bike hire data.
    
    Args:
        csv_files: List of CSV file paths to process
        return_combined: If True, also return the combined raw data before aggregation
        parquet_path: If provided, save the aggregated data to a Parquet file
        should_load_to_postgres: If True, load the aggregated data into a PostgreSQL database
        
    Returns:
        Tuple of (aggregated_df, combined_df if requested else None)
    """
    station_name_mapping, station_to_cluster_mapping = load_station_mappings()
    start_counts_list = []
    end_counts_list = []
    all_clusters = set()
    min_date = None
    max_date = None
    processed_lfs = [] if return_combined else None
    
    for file_path in csv_files:
        lf = process_file(file_path, station_name_mapping, station_to_cluster_mapping)
        
        # Collect clusters
        clusters_df = lf.select("Start cluster", "End cluster").unique().collect()
        clusters = set()
        for col in ["Start cluster", "End cluster"]:
            clusters.update(c for c in clusters_df[col].to_list() if c is not None)
        all_clusters.update(clusters)
        
        # Collect dates
        dates_df = lf.select(
            pl.col("Start Date").min().alias("min_start"),
            pl.col("End Date").max().alias("max_end")
        ).collect()
        current_min = dates_df["min_start"][0]
        current_max = dates_df["max_end"][0]
        
        if min_date is None or current_min < min_date:
            min_date = current_min
        if max_date is None or current_max > max_date:
            max_date = current_max
        
        lf = lf.with_columns([
            pl.col("Start Date").dt.truncate("30m").alias("Start Interval"),
            pl.col("End Date").dt.truncate("30m").alias("End Interval")
        ])
        
        # Collect counts
        start_counts = (
            lf.select(["Start cluster", "Start Interval"])
            .rename({"Start cluster": "Cluster", "Start Interval": "Interval"})
            .group_by(["Cluster", "Interval"])
            .agg(pl.len().alias("Starts"))
            .collect()
        )
        end_counts = (
            lf.select(["End cluster", "End Interval"])
            .rename({"End cluster": "Cluster", "End Interval": "Interval"})
            .group_by(["Cluster", "Interval"])
            .agg(pl.len().alias("Ends"))
            .collect()
        )
        
        start_counts_list.append(start_counts)
        end_counts_list.append(end_counts)
        
        if return_combined:
            processed_lfs.append(lf)
    
    if not start_counts_list or not all_clusters:
        print("No valid data processed.")
        return pl.DataFrame(), None
    
    # Combine counts
    all_start_counts = (
        pl.concat(start_counts_list)
        .group_by(["Cluster", "Interval"])
        .agg(pl.col("Starts").sum())
    )
    all_end_counts = (
        pl.concat(end_counts_list)
        .group_by(["Cluster", "Interval"])
        .agg(pl.col("Ends").sum())
    )
    
    # Create complete time series
    all_intervals = generate_time_intervals(min_date, max_date)
    base_df = create_complete_time_series(list(all_clusters), all_intervals)
    
    # Join counts
    aggregated_df = (
        base_df
        .join(all_start_counts, on=["Cluster", "Interval"], how="left")
        .join(all_end_counts, on=["Cluster", "Interval"], how="left")
        .fill_null(0)
    )
    
    aggregated_df = aggregated_df.rename(PROCESSED_DATA_COLUMN_MAPPING, strict=False)
    aggregated_df = add_features(aggregated_df)

    if parquet_dir:
        current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
        parquet_path = parquet_dir / f"aggregated_rides_merged_{current_time}.parquet"
        aggregated_df.write_parquet(parquet_path)
        print(f"Aggregated data saved to Parquet at {parquet_path}")

    if should_load_to_postgres:
        load_polars_to_postgres(aggregated_df, POSTGRES_AGGREGATED_TABLE, POSTGRES_PARAMS)

    print("Pipeline completed")

    combined_df = None
    if return_combined and processed_lfs:
        combined_lf = pl.concat(processed_lfs)
        combined_df = combined_lf.collect()

    return aggregated_df, combined_df


def load_polars_to_postgres(
    df: pl.DataFrame,
    table_name: str,
    conn_params: Dict[str, Any],
) -> None:
    """
    Load a Polars DataFrame into a PostgreSQL table using COPY.

    Parameters
    ----------
    df : pl.DataFrame
        DataFrame containing data to load.
    table_name : str
        Target table name in PostgreSQL.
    conn_params : Dict[str, Any]
        psycopg2 connection parameters.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix='.csv') as f:
        temp_file = f.name
    
    df.write_csv(temp_file)
    
    conn = psycopg2.connect(**conn_params)
    cursor = conn.cursor()
    
    print(f"Loading data into table '{table_name}' from {temp_file}")
    copy_query = f"""
    COPY {table_name} (
        cluster,
        interval,
        starts,
        ends,
        day_of_week,
        hour_of_day,
        month,
        day_of_year,
        is_peak,
        temperature,
        precipitation,
        rain,
        wind_speed,
        holiday
    )
    FROM STDIN WITH CSV HEADER
    """
    
    with open(temp_file, 'r') as f:
        cursor.copy_expert(copy_query, f)
    
    conn.commit()
    
    print(f"Loaded {len(df)} rows into table '{table_name}'")
    
    cursor.close()
    conn.close()
    
    os.unlink(temp_file)