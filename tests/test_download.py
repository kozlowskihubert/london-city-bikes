from src import download

PAGE_1 = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult>
  <IsTruncated>true</IsTruncated>
  <NextContinuationToken>token+1</NextContinuationToken>
  <Contents><Key>usage-stats/100JourneyDataExtract07Mar2018-13Mar2018.csv</Key></Contents>
  <Contents><Key>usage-stats/cycling-load.json</Key></Contents>
</ListBucketResult>"""

PAGE_2 = """<?xml version="1.0" encoding="UTF-8"?>
<ListBucketResult>
  <IsTruncated>false</IsTruncated>
  <Contents><Key>usage-stats/99JourneyDataExtract28Feb2018-06Mar2018.csv</Key></Contents>
  <Contents><Key>usage-stats/01JourneyDataExtract04Jan2016-10Jan2016.csv</Key></Contents>
</ListBucketResult>"""


class FakeResponse:
    def __init__(self, text):
        self.text = text

    def raise_for_status(self):
        pass


def test_get_links_follows_pagination_and_filters(monkeypatch):
    calls = []

    def fake_get(url, params, timeout):
        calls.append(params)
        return FakeResponse(PAGE_2 if "continuation-token" in params else PAGE_1)

    monkeypatch.setattr(download.requests, "get", fake_get)

    links = download.get_links([2018])

    assert links == [
        download.BASE_URL + "usage-stats/100JourneyDataExtract07Mar2018-13Mar2018.csv",
        download.BASE_URL + "usage-stats/99JourneyDataExtract28Feb2018-06Mar2018.csv",
    ]
    assert calls[1]["continuation-token"] == "token+1"


def test_sort_links_by_number():
    links = [
        "https://x/usage-stats/100JourneyDataExtract07Mar2018-13Mar2018.csv",
        "https://x/usage-stats/99JourneyDataExtract28Feb2018-06Mar2018.csv",
    ]
    assert download.sort_links_by_number(links) == links[::-1]
