from datetime import date

import polars as pl
import pytest

from src import download_external as dx
from src.dataset_preprocessing import load_holiday_data


class FakeResponse:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        pass

    def json(self):
        return self.payload


def fake_hourly(start: str, hours: int, missing_tail: int = 0) -> dict:
    stamps = [f"{start}T{h:02d}:00" for h in range(hours)]
    values = [1.25] * (hours - missing_tail) + [None] * missing_tail
    return {"time": stamps, **{var: list(values) for var in dx.WEATHER_VARIABLES}}


def test_year_chunks_split_on_calendar_years():
    assert dx.year_chunks(date(2023, 6, 1), date(2025, 2, 10)) == [
        (date(2023, 6, 1), date(2023, 12, 31)),
        (date(2024, 1, 1), date(2024, 12, 31)),
        (date(2025, 1, 1), date(2025, 2, 10)),
    ]


def test_fetch_weather_requests_utc_and_fixed_elevation(monkeypatch):
    captured = {}

    def fake_get(url, params, timeout):
        captured.update(params)
        return FakeResponse({"hourly": fake_hourly("2024-01-01", 24)})

    monkeypatch.setattr(dx.requests, "get", fake_get)
    dx.fetch_weather(date(2024, 1, 1), date(2024, 1, 1))

    assert captured["timezone"] == "GMT"
    assert captured["elevation"] == dx.ELEVATION
    assert captured["hourly"].split(",") == list(dx.WEATHER_VARIABLES)


def test_download_weather_writes_original_export_format(monkeypatch, tmp_path):
    monkeypatch.setattr(dx, "fetch_weather", lambda start, end: fake_hourly("2024-01-01", 24, missing_tail=3))
    out = tmp_path / "weather.csv"

    rows = dx.download_weather(date(2024, 1, 1), date(2024, 1, 1), out)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert rows == 21  # trailing hours not yet in the archive are dropped
    assert lines[0] == "time,temperature_2m (°C),precipitation (mm),rain (mm),wind_speed_10m (km/h)"
    assert lines[1] == "2024-01-01T00:00,1.2,1.25,1.25,1.2"  # 1 / 2 / 2 / 1 decimals, like the export
    assert not (tmp_path / "weather.csv.part").exists()


def test_download_weather_fails_on_gaps_inside_the_range(monkeypatch, tmp_path):
    hourly = fake_hourly("2024-01-01", 24)
    hourly["rain"][5] = None
    monkeypatch.setattr(dx, "fetch_weather", lambda start, end: hourly)

    with pytest.raises(ValueError, match="2024-01-01T05:00"):
        dx.download_weather(date(2024, 1, 1), date(2024, 1, 1), tmp_path / "weather.csv")


def test_bank_holidays_are_weekday_days_off_in_england():
    days = {day for day, _ in dx.get_bank_holidays(range(2021, 2023))}

    assert date(2021, 12, 27) in days and date(2021, 12, 28) in days  # Christmas/Boxing Day substitutes
    assert date(2021, 12, 25) not in days                             # Saturday, not a day off
    assert date(2022, 9, 19) in days                                  # one-off: State Funeral
    assert date(2022, 3, 17) not in days                              # St Patrick's Day: Northern Ireland only
    assert all(day.weekday() < 5 for day in days)


def test_holidays_csv_is_readable_by_preprocessing(monkeypatch, tmp_path):
    out = tmp_path / "bank_holidays.csv"
    dx.download_holidays(range(2024, 2025), out)
    monkeypatch.setattr("src.dataset_preprocessing.HOLIDAYS_DATA_PATH", out)

    dates = load_holiday_data()

    assert dates.dtype == pl.Date
    assert dates.to_list()[0] == date(2024, 1, 1)
    assert len(dates) == 8
