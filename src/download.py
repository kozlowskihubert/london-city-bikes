"""
Download raw TfL cycle hire journey data.

    python -m src.download
"""
import logging
import re
from pathlib import Path
from typing import Iterable, List, Union

import requests
from bs4 import BeautifulSoup

from src.const import MAX_YEAR, MIN_YEAR
from src.paths import TF_CYCLING_DATA_DIR

logger = logging.getLogger(__name__)

BASE_URL = "https://cycling.data.tfl.gov.uk/"
API_URL = "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk"
PREFIX = "usage-stats/"
REQUEST_TIMEOUT = 60  # seconds


def get_links(years: Iterable[int], base_url: str = BASE_URL, api_url: str = API_URL,
              prefix: str = PREFIX) -> List[str]:
    """List journey CSV files for the given years using the S3 bucket listing (handles pagination)."""
    years = [str(year) for year in years]
    links = []
    continuation_token = None

    while True:
        params = {"list-type": 2, "prefix": prefix}
        if continuation_token:
            params["continuation-token"] = continuation_token

        response = requests.get(api_url, params=params, timeout=REQUEST_TIMEOUT)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, "xml")

        contents = soup.find_all("Contents")
        logger.info("Found %d items on this page", len(contents))

        for content in contents:
            key = content.find("Key").text
            if "JourneyDataExtract" in key and key.endswith(".csv") and any(year in key for year in years):
                links.append(base_url + key)

        is_truncated = soup.find("IsTruncated")
        if not is_truncated or is_truncated.text != "true":
            break
        continuation_token = soup.find("NextContinuationToken").text

    logger.info("Found %d links in total", len(links))
    return links


def sort_links_by_number(links: List[str]) -> List[str]:
    pattern = re.compile(r'usage-stats/(\d{2,3})JourneyDataExtract')
    return sorted(links, key=lambda link: int(pattern.search(link).group(1)))


def download_files(links: Iterable[str], output_dir: Union[str, Path]) -> None:
    """Download files that are not present yet. Writes to a .part file first so interrupted downloads are retried."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for link in links:
        filename = output_dir / link.split("/")[-1]
        if filename.exists():
            logger.info("Skipping (already exists): %s", filename)
            continue

        part_file = filename.with_name(filename.name + ".part")
        try:
            with requests.get(link, stream=True, timeout=REQUEST_TIMEOUT) as response:
                response.raise_for_status()
                with open(part_file, "wb") as f:
                    for chunk in response.iter_content(chunk_size=8192):
                        f.write(chunk)
            part_file.replace(filename)
            logger.info("Downloaded: %s", filename)
        except requests.RequestException as e:
            logger.error("Failed to download %s: %s", link, e)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    links = sort_links_by_number(get_links(range(MIN_YEAR, MAX_YEAR + 1)))
    download_files(links, TF_CYCLING_DATA_DIR)
