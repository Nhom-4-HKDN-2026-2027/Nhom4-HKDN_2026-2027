from datetime import UTC, datetime
from pathlib import Path

import pytest

from news_agent.scanner import parse_rss_feed, scan_feeds

FIXTURE_PATH = Path(__file__).parent / "fixtures" / "rss_sample.xml"


@pytest.fixture
def rss_content():
    return FIXTURE_PATH.read_bytes()


def test_parse_rss_feed_returns_calendar_schema(rss_content):
    result = parse_rss_feed(
        rss_content,
        source="rss:vnexpress",
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    expected_columns = [
        "date",
        "city",
        "type",
        "name",
        "source",
        "source_url",
        "fetched_at_utc",
    ]

    assert list(result.columns) == expected_columns
    assert len(result) == 2


def test_parse_rss_feed_detects_city_and_category(rss_content):
    result = parse_rss_feed(
        rss_content,
        source="rss:vnexpress",
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    hanoi = result[result["city"] == "Hanoi"].iloc[0]
    hcmc = result[result["city"] == "HCMC"].iloc[0]

    # Weather alert has priority over holiday for the same date and city.
    assert hanoi["type"] == "weather_alert"
    assert hanoi["name"] == "Hà Nội cảnh báo mưa lớn trong ngày"

    assert hcmc["type"] == "event"
    assert hcmc["name"] == "TP.HCM tổ chức lễ hội âm nhạc"


def test_parse_rss_feed_preserves_vietnamese_accents(rss_content):
    result = parse_rss_feed(
        rss_content,
        source="rss:vnexpress",
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    assert result["name"].str.contains("Hà Nội", regex=False).any()
    assert "TP.HCM tổ chức lễ hội âm nhạc" in result["name"].tolist()


def test_parse_rss_feed_converts_publication_date_to_local_date(rss_content):
    result = parse_rss_feed(
        rss_content,
        source="rss:vnexpress",
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    # 02:00 UTC on Jan 1 becomes 09:00 in Vietnam.
    assert set(result["date"]) == {"2027-01-01"}


def test_parse_rss_feed_deduplicates_date_city(rss_content):
    result = parse_rss_feed(
        rss_content,
        source="rss:vnexpress",
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    assert not result.duplicated(["date", "city"]).any()


def test_parse_rss_feed_keeps_source_information(rss_content):
    result = parse_rss_feed(
        rss_content,
        source="rss:vnexpress",
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    assert (result["source"] == "rss:vnexpress").all()
    assert result["source_url"].notna().all()
    assert (result["fetched_at_utc"] == "2027-01-01T06:00:00Z").all()


def test_scan_feeds_works_without_network(rss_content):
    def fake_fetcher(url):
        return rss_content

    result = scan_feeds(
        feeds={"rss:test": "https://example.com/feed.xml"},
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
        fetcher=fake_fetcher,
    )

    assert len(result) == 2
    assert (result["source"] == "rss:test").all()


def test_scan_feeds_returns_empty_when_no_feed_matches():
    xml_content = b"""<?xml version="1.0"?>
    <rss version="2.0">
        <channel>
            <item>
                <title>General economic news</title>
                <description>Unrelated news.</description>
                <link>https://example.com/economy</link>
            </item>
        </channel>
    </rss>
    """

    result = scan_feeds(
        feeds={"rss:test": "https://example.com/feed.xml"},
        fetcher=lambda url: xml_content,
        fetched_at_utc=datetime(2027, 1, 1, 6, 0, tzinfo=UTC),
    )

    assert result.empty
    assert len(result.columns) == 7


def test_parse_rss_feed_rejects_naive_fetch_timestamp(rss_content):
    with pytest.raises(ValueError, match="timezone-aware"):
        parse_rss_feed(
            rss_content,
            source="rss:test",
            fetched_at_utc=datetime(2027, 1, 1, 6, 0),
        )
