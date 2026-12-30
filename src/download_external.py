"""
Download external data used as model features: hourly weather (Open-Meteo) and bank holidays (England).

    python -m src.download_external --start 2024-01-01 --end 2026-05-31 --weather-output data/x.csv

Weather timestamps are UTC. TfL journey timestamps are London local time (GMT/BST), so the two have
to be aligned before joining; this script only stores the raw data.
"""
import argparse
import csv
import logging
from datetime import date, timedelta
from pathlib import Path

import holidays
import requests

from src.const import MIN_YEAR
from src.paths import HOLIDAYS_DATA_PATH, WEATHER_DATA_PATH

logger = logging.getLogger(__name__)

ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
LATITUDE = 51.49
LONGITUDE = -0.16
ELEVATION = 23
REQUEST_TIMEOUT = 120

WEATHER_VARIABLES = {
    "temperature_2m": ("temperature_2m (°C)", 1),
    "precipitation": ("precipitation (mm)", 2),
    "rain": ("rain (mm)", 2),
    "wind_speed_10m": ("wind_speed_10m (km/h)", 1),
}


def year_chunks(start: date, end: date) -> list[tuple[date, date]]:
    """Split [start, end] into calendar-year pieces, so a single request never gets too large."""
    chunks = []
    chunk_start = start
    while chunk_start <= end:
        chunk_end = min(date(chunk_start.year, 12, 31), end)
        chunks.append((chunk_start, chunk_end))
        chunk_start = chunk_end + timedelta(days=1)
    return chunks


def fetch_weather(start: date, end: date) -> dict[str, list]:
    """Hourly weather for [start, end] (inclusive), timestamps in UTC.

    The timezone is GMT on purpose: Open-Meteo applies ONE fixed offset to the whole request (the offset
    valid on the day of the request), so "Europe/London" would give different hours depending on when
    the script is run. UTC is unambiguous and is converted to London time in preprocessing.
    """
    params = {
        "latitude": LATITUDE,
        "longitude": LONGITUDE,
        "elevation": ELEVATION,
        "start_date": start.isoformat(),
        "end_date": end.isoformat(),
        "hourly": ",".join(WEATHER_VARIABLES),
        "timezone": "GMT",
    }
    response = requests.get(ARCHIVE_URL, params=params, timeout=REQUEST_TIMEOUT)
    response.raise_for_status()
    return response.json()["hourly"]


def drop_trailing_missing(hourly: dict[str, list]) -> dict[str, list]:
    """The archive lags a few days behind today; those last hours come back as nulls."""
    n = len(hourly["time"])
    while n and all(hourly[var][n - 1] is None for var in WEATHER_VARIABLES):
        n -= 1
    return {key: values[:n] for key, values in hourly.items()}


def download_weather(start: date, end: date, output_path: str | Path = WEATHER_DATA_PATH) -> int:
    """Download hourly weather and write it as CSV. Returns the number of rows written."""
    columns = {var: [] for var in ["time", *WEATHER_VARIABLES]}
    for chunk_start, chunk_end in year_chunks(start, end):
        logger.info("Weather %s .. %s", chunk_start, chunk_end)
        hourly = fetch_weather(chunk_start, chunk_end)
        for key, values in columns.items():
            values.extend(hourly[key])
    columns = drop_trailing_missing(columns)

    missing = [t for i, t in enumerate(columns["time"]) if any(columns[v][i] is None for v in WEATHER_VARIABLES)]
    if missing:
        raise ValueError(f"{len(missing)} hours with missing weather values, first: {missing[0]}")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    part_file = output_path.with_name(output_path.name + ".part")
    with open(part_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["time", *(name for name, _ in WEATHER_VARIABLES.values())])
        for i, timestamp in enumerate(columns["time"]):
            writer.writerow([timestamp, *(f"{columns[var][i]:.{decimals}f}"
                                          for var, (_, decimals) in WEATHER_VARIABLES.items())])
    part_file.replace(output_path)

    rows = len(columns["time"])
    logger.info("Saved %d hours (%s .. %s) to %s", rows, columns["time"][0], columns["time"][-1], output_path)
    return rows


def get_bank_holidays(years: range) -> list[tuple[date, str]]:
    """Bank holidays in England (TfL operates in London), including one-off ones, e.g. 2022-09-19.

    When a holiday falls on a weekend, the library returns both the calendar date (e.g. Sat 2021-12-25)
    and the substitute weekday ("Christmas Day (observed)"). Only the weekday is a day off work, so the
    weekend dates are dropped; the result matches the official GOV.UK list.
    """
    england = holidays.UK(subdiv="ENG", years=years)
    return sorted((day, name) for day, name in england.items() if day.weekday() < 5)


def download_holidays(years: range, output_path: str | Path = HOLIDAYS_DATA_PATH) -> int:
    """Write bank holidays as CSV (Year,Date,Holiday). Returns the number of rows written."""
    rows = get_bank_holidays(years)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["Year", "Date", "Holiday"])
        for day, name in rows:
            writer.writerow([day.year, day.isoformat(), name])
    logger.info("Saved %d bank holidays (%d-%d) to %s", len(rows), years.start, years.stop - 1, output_path)
    return len(rows)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--start", type=date.fromisoformat, default=date(MIN_YEAR, 1, 1))
    parser.add_argument("--end", type=date.fromisoformat, default=date.today(),
                        help="inclusive; days the archive does not have yet are skipped")
    parser.add_argument("--weather-output", type=Path, default=WEATHER_DATA_PATH)
    parser.add_argument("--holidays-output", type=Path, default=HOLIDAYS_DATA_PATH)
    return parser.parse_args()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    args = parse_args()

    download_weather(args.start, args.end, args.weather_output)
    download_holidays(range(args.start.year, args.end.year + 1), args.holidays_output)
