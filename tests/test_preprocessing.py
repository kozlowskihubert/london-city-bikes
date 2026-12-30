from datetime import datetime, timedelta

import polars as pl

from src import dataset_preprocessing as dp


def test_assign_clusters_drops_unknown_stations():
    rides = pl.LazyFrame({
        "Start station": ["A", "B", "X"],
        "End station": ["B", "A", "A"],
    })
    result = dp.assign_clusters(rides, {"A": 0, "B": 1}).collect()

    assert result["Start cluster"].to_list() == [0, 1]
    assert result["End cluster"].to_list() == [1, 0]


def test_filter_invalid_rides_uses_seconds():
    rides = pl.LazyFrame({
        "Start station": ["A", "A", "A"],
        "End station": ["A", "A", "B"],
        "Start Date": [datetime(2020, 1, 1, 10, 0)] * 3,
        "End Date": [datetime(2020, 1, 1, 10, 0, 30), datetime(2020, 1, 1, 10, 5), datetime(2020, 1, 1, 10, 0, 30)],
    })
    result = dp.filter_invalid_rides(dp.calculate_duration(rides)).collect()

    # Only the 30-second round trip (same station) is removed
    assert result.height == 2
    assert result["Duration_Seconds"].to_list() == [300, 30]


def test_count_rides_and_complete_grid():
    rides = pl.LazyFrame({
        "Start cluster": [0, 0, 1],
        "End cluster": [1, 1, 1],
        "Start Date": [datetime(2020, 1, 1, 10, 5), datetime(2020, 1, 1, 10, 25), datetime(2020, 1, 1, 11, 10)],
        "End Date": [datetime(2020, 1, 1, 10, 40), datetime(2020, 1, 1, 10, 50), datetime(2020, 1, 1, 11, 20)],
    })
    starts = dp.count_rides(rides, "Start")
    ends = dp.count_rides(rides, "End")
    grid = dp.build_complete_grid([starts, ends])

    assert starts.sort("Cluster")["Starts"].to_list() == [2, 1]
    # 2 clusters x 3 intervals (10:00, 10:30, 11:00)
    assert grid.height == 6
    assert grid["Interval"].min() == datetime(2020, 1, 1, 10, 0)
    assert grid["Interval"].max() == datetime(2020, 1, 1, 11, 0)


def test_aggregate_counts_grid_spans_starts_only():
    """A long hire returned after the last start must not extend the dataset with near-empty intervals."""
    rides = pl.LazyFrame({
        "Start cluster": [0, 1],
        "End cluster": [1, 0],
        "Start Date": [datetime(2020, 1, 1, 10, 5), datetime(2020, 1, 1, 10, 35)],
        "End Date": [datetime(2020, 1, 1, 10, 20), datetime(2020, 1, 3, 9, 0)],
    })
    result = dp.aggregate_counts([dp.count_rides(rides, "Start")], [dp.count_rides(rides, "End")])

    assert result["Interval"].max() == datetime(2020, 1, 1, 10, 30)
    assert result.height == 4  # 2 clusters x (10:00, 10:30)
    assert result["Starts"].sum() == 2
    assert result["Ends"].sum() == 1  # the return on 3 Jan is outside the covered range

def test_add_peak_hour_indicator():
    df = pl.DataFrame({
        "HourOfDay": [8, 10, 18, 14, 14],
        "DayOfWeek": [1, 1, 5, 6, 3],
    })
    assert dp.add_peak_hour_indicator(df)["IsPeak"].to_list() == [1, 0, 1, 1, 0]


def test_add_holiday_indicator():
    df = pl.DataFrame({"interval": [datetime(2020, 12, 25, 10), datetime(2020, 12, 24, 10)]})
    holidays = pl.Series([datetime(2020, 12, 25).date()])
    assert dp.add_holiday_indicator(df, holidays)["Holiday"].to_list() == [1, 0]


def utc_weather(start: datetime, hours: int) -> pl.DataFrame:
    """Hourly UTC weather whose value is the hour index, so shifts are easy to read."""
    return pl.DataFrame({
        "interval": [start + timedelta(hours=h) for h in range(hours)],
        "temp": [float(h) for h in range(hours)],
    })


def local_values(df: pl.DataFrame, day: str) -> dict[int, float]:
    day_rows = df.filter(pl.col("interval").dt.date() == pl.lit(day).str.to_date())
    return dict(zip(day_rows["interval"].dt.hour().to_list(), day_rows["temp"].to_list(), strict=True))


def test_weather_utc_to_london_winter_unchanged_summer_shifted():
    result = dp.weather_utc_to_london(utc_weather(datetime(2023, 1, 15), 24 * 200))

    winter = local_values(result, "2023-01-15")
    assert winter[8] == 8.0                      # GMT == UTC
    summer = result.filter(pl.col("interval") == datetime(2023, 7, 1, 8))
    utc_7 = (datetime(2023, 7, 1, 7) - datetime(2023, 1, 15)).total_seconds() / 3600
    assert summer["temp"].item() == utc_7       # 08:00 BST is 07:00 UTC


def test_weather_utc_to_london_handles_dst_changes():
    spring = dp.weather_utc_to_london(utc_weather(datetime(2023, 3, 25), 72))
    autumn = dp.weather_utc_to_london(utc_weather(datetime(2023, 10, 28), 72))

    march = local_values(spring, "2023-03-26")   # clocks go 01:00 GMT -> 02:00 BST
    assert len(march) == 24                      # the hour that never happened is still in the grid
    assert march[0] == 24.0 and march[1] == 24.0 and march[2] == 25.0  # filled with the previous hour

    october = local_values(autumn, "2023-10-29")  # 01:00 local happens twice (00:00 and 01:00 UTC)
    assert len(october) == 24
    assert october[1] == (24.0 + 25.0) / 2        # both UTC hours averaged
    assert october[2] == 26.0

    for df in (spring, autumn):                   # a regular hourly grid, no duplicates or gaps
        assert (df["interval"].diff().drop_nulls() == timedelta(hours=1)).all()
