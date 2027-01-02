"""Fetch and parse RSS feeds into the shared calendar contract."""

from __future__ import annotations

import html
import logging
import re
import unicodedata
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from ingest.calendar_contract import (
    CALENDAR_COLUMNS,
    CITY_TIMEZONES,
    resolve_agent_duplicates,
    validate_calendar_table,
)
from news_agent.sources import CATEGORY_KEYWORDS, CITY_ALIASES, RSS_FEEDS

LOGGER = logging.getLogger(__name__)

DEFAULT_TIMEOUT = 20
USER_AGENT = "Nhom4-NewsAgent/1.0 (RSS calendar data collection)"


def _fold_text(value: str) -> str:
    """Remove Vietnamese accents and normalize text for keyword matching."""
    normalized = unicodedata.normalize("NFD", value.casefold())
    normalized = "".join(char for char in normalized if unicodedata.category(char) != "Mn")
    return normalized.replace("đ", "d")


def _clean_text(value: str) -> str:
    """Remove HTML markup and normalize whitespace."""
    value = html.unescape(value)
    value = re.sub(r"<[^>]+>", " ", value)
    return " ".join(value.split())


def _local_name(tag: str) -> str:
    """Return an XML tag name without its namespace."""
    return tag.rsplit("}", 1)[-1].lower()


def _child_text(element: ET.Element, names: set[str]) -> str:
    """Read the text of the first matching direct child element."""
    for child in element:
        if _local_name(child.tag) in names:
            text = "".join(child.itertext()).strip()
            if text:
                return text

            href = child.attrib.get("href", "").strip()
            if href:
                return href

    return ""


def _parse_published_time(value: str, fallback: datetime) -> datetime:
    """Parse an RSS publication timestamp and return an aware UTC datetime."""
    if not value.strip():
        return fallback

    try:
        timestamp = parsedate_to_datetime(value)
    except (TypeError, ValueError, OverflowError):
        try:
            timestamp = pd.Timestamp(value).to_pydatetime()
        except (TypeError, ValueError, OverflowError):
            LOGGER.warning("Could not parse RSS publication time: %r", value)
            return fallback

    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=UTC)

    return timestamp.astimezone(UTC)


def _detect_cities(text: str) -> list[str]:
    """Return configured cities explicitly mentioned in the news text."""
    folded_text = _fold_text(text)
    detected = []

    for city, aliases in CITY_ALIASES.items():
        for alias in aliases:
            folded_alias = _fold_text(alias)
            if folded_alias in folded_text:
                detected.append(city)
                break

    return detected


def _classify_news(text: str) -> str | None:
    """Classify a news item using configured keywords."""
    folded_text = _fold_text(text)

    # Weather alerts take precedence if an item matches multiple categories.
    for category in ("weather_alert", "event", "holiday"):
        for keyword in CATEGORY_KEYWORDS[category]:
            if keyword == "bão":
                if keyword in text.casefold():
                    return category
                continue

            if _fold_text(keyword) in folded_text:
                return category

    return None


def _empty_result() -> pd.DataFrame:
    """Return an empty DataFrame with the exact calendar schema."""
    return pd.DataFrame({column: pd.Series(dtype="string") for column in CALENDAR_COLUMNS})


def parse_rss_feed(
    xml_content: str | bytes,
    *,
    source: str,
    fetched_at_utc: datetime | None = None,
) -> pd.DataFrame:
    """Parse RSS 2.0 or Atom XML into validated calendar rows.

    One article can produce one row per detected city. Rows are deduplicated
    to satisfy the calendar contract's unique (date, city) key.
    """
    fetched_at = fetched_at_utc or datetime.now(UTC)

    if fetched_at.tzinfo is None:
        raise ValueError("fetched_at_utc must be timezone-aware")

    fetched_at = fetched_at.astimezone(UTC)
    fetched_text = fetched_at.strftime("%Y-%m-%dT%H:%M:%SZ")

    root = ET.fromstring(xml_content)
    entries = [element for element in root.iter() if _local_name(element.tag) in {"item", "entry"}]

    rows = []

    for entry in entries:
        title = _clean_text(_child_text(entry, {"title"}))
        summary = _clean_text(_child_text(entry, {"description", "summary", "content"}))
        link = _child_text(entry, {"link", "guid"}).strip()

        # Atom feeds may provide the article URL in a link href attribute.
        if not link:
            for child in entry:
                if _local_name(child.tag) == "link":
                    link = child.attrib.get("href", "").strip()
                    if link:
                        break

        if not title or not link:
            continue

        searchable_text = f"{title} {summary}"
        cities = _detect_cities(searchable_text)
        category = _classify_news(searchable_text)

        if not cities or category is None:
            continue

        published_text = _child_text(
            entry,
            {"pubdate", "published", "updated", "date"},
        )
        published_at = _parse_published_time(published_text, fetched_at)

        for city in cities:
            local_date = published_at.astimezone(ZoneInfo(CITY_TIMEZONES[city])).strftime(
                "%Y-%m-%d"
            )

            rows.append(
                {
                    "date": local_date,
                    "city": city,
                    "type": category,
                    "name": title,
                    "source": source,
                    "source_url": link,
                    "fetched_at_utc": fetched_text,
                }
            )

    if not rows:
        return _empty_result()

    frame = pd.DataFrame(rows, columns=CALENDAR_COLUMNS)

    # Multiple articles may mention the same city on the same local date.
    # Apply the shared contract's priority and deduplication rules.
    deduplicated = resolve_agent_duplicates(frame)

    return validate_calendar_table(deduplicated, allow_empty=True)


def fetch_rss_feed(url: str, *, timeout: int = DEFAULT_TIMEOUT) -> bytes:
    """Download one RSS feed."""
    response = requests.get(
        url,
        timeout=timeout,
        headers={"User-Agent": USER_AGENT},
    )
    response.raise_for_status()
    return response.content


def scan_feeds(
    feeds: Mapping[str, str] | None = None,
    *,
    timeout: int = DEFAULT_TIMEOUT,
    fetched_at_utc: datetime | None = None,
    fetcher: Callable[[str], bytes] | None = None,
) -> pd.DataFrame:
    """Fetch configured RSS feeds and combine their calendar rows.

    A failed feed is logged and skipped; other feeds continue to run.
    ``fetcher`` can be injected by tests to avoid network access.
    """
    configured_feeds = feeds if feeds is not None else RSS_FEEDS
    download = fetcher or (lambda url: fetch_rss_feed(url, timeout=timeout))

    batches = []

    for source, url in configured_feeds.items():
        try:
            xml_content = download(url)
            batch = parse_rss_feed(
                xml_content,
                source=source,
                fetched_at_utc=fetched_at_utc,
            )
            if not batch.empty:
                batches.append(batch)
        except (requests.RequestException, ET.ParseError, ValueError):
            LOGGER.exception("Failed to scan RSS source %s (%s)", source, url)

    if not batches:
        return _empty_result()

    combined = pd.concat(batches, ignore_index=True)
    deduplicated = resolve_agent_duplicates(combined)

    return validate_calendar_table(deduplicated, allow_empty=True)
