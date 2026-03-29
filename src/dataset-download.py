import os
import requests
import re
from bs4 import BeautifulSoup

from src.paths import TF_CYCLING_DATA_DIR

def get_links(years, 
    base_url = "https://cycling.data.tfl.gov.uk/",
    api_url = "https://s3-eu-west-1.amazonaws.com/cycling.data.tfl.gov.uk",
    prefix = "usage-stats/"
              ):

    links = []
    continuation_token = None

    while True:
        url = f"{api_url}?list-type=2&prefix={prefix}"
        if continuation_token:
            url += f"&continuation-token={continuation_token}"

        response = requests.get(url)
        soup = BeautifulSoup(response.text, "xml")

        contents = soup.find_all("Contents")
        print(f"Found {len(contents)} items on this page")

        for content in contents:
            key = content.find("Key").text

            if (
                "JourneyDataExtract" in key
                and any(str(year) in key for year in years)
                and key.endswith(".csv")
            ):
                links.append(base_url + key)

        is_truncated = soup.find("IsTruncated")
        if not is_truncated or is_truncated.text != "true":
            break

        continuation_token = soup.find("NextContinuationToken").text

    print(f"FINAL: Found {len(links)} links.")
    return links




def sort_links_by_number(links):
    pattern = r'usage-stats/(\d{2,3})JourneyDataExtract'

    sorted_links = sorted(links, key=lambda link: int(re.search(pattern, link).group(1)))
    
    return sorted_links


def download_files(links, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    for link in links:
        try:
            filename = os.path.join(output_dir, link.split("/")[-1])
            if os.path.exists(filename):
                print(f"Skipping (already exists): {filename}")
                continue

            response = requests.get(link, stream=True)
            response.raise_for_status()

            with open(filename, "wb") as f:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
            print(f"Downloaded: {filename}")
        except Exception as e:
            print(f"Failed to download {link}: {e}")


if __name__ == "__main__":
    years_to_download = [2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    print("Getting links...")
    links = get_links(years_to_download)
    sorted_links = sort_links_by_number(links)

    print("Downloading files...")
    download_files(sorted_links, TF_CYCLING_DATA_DIR)
