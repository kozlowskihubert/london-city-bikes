from datetime import datetime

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
