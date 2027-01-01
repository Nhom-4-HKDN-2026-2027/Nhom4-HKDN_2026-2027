"""Run the News Agent RSS scan and store calendar events."""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, datetime

from news_agent.scanner import scan_feeds
from news_agent.storage import save_calendar_parquet, upload_calendar_parquet

LOGGER = logging.getLogger(__name__)


def run(*, upload: bool = False) -> int:
    """Scan RSS feeds, save local Parquet, and optionally upload to R2."""
    fetched_at = datetime.now(UTC)

    LOGGER.info("Starting News Agent scan")

    frame = scan_feeds(fetched_at_utc=fetched_at)

    if frame.empty:
        LOGGER.info("No matching calendar events found")
        return 0

    output_path = save_calendar_parquet(frame)

    if output_path is None:
        LOGGER.info("No output file created")
        return 0

    LOGGER.info("Saved %s calendar rows to %s", len(frame), output_path)

    if upload:
        object_key = upload_calendar_parquet(output_path)
        LOGGER.info("Uploaded Parquet file to R2: %s", object_key)

    return len(frame)


def main() -> None:
    parser = argparse.ArgumentParser(description="Scan RSS news and create calendar event data.")
    parser.add_argument(
        "--upload",
        action="store_true",
        help="Upload the generated Parquet file to Cloudflare R2.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show informational logs.",
    )

    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        run(upload=args.upload)
    except Exception:
        LOGGER.exception("News Agent run failed")
        raise


if __name__ == "__main__":
    main()
