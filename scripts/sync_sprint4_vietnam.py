"""Restore complete #93 R2 snapshots into a dedicated Sprint 4 monitoring cache."""

import argparse
import logging
import os
import time
from pathlib import Path

from dotenv import load_dotenv

from ingest.live_vietnam_storage import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_R2_PREFIX,
    load_r2_observations_and_runs,
    write_idempotent_partitions,
)
from scripts.capture_sprint4_serving import Capture, closed_hour, read_window
from scripts.shared_data import create_s3_client


def check_cache(cache: Path):
    cache = cache.resolve()
    marker = cache / ".s4-vietnam-cache"
    if cache.is_relative_to(Path(DEFAULT_OUTPUT_DIR).resolve()) or (
        cache.exists() and not marker.is_file() and any(cache.iterdir())
    ):
        raise ValueError("Use an empty monitoring cache outside the ingest directory")


def sync(cache: Path):
    check_cache(cache)
    frame, runs, raw = load_r2_observations_and_runs()
    if frame.empty:
        raise ValueError("No complete Vietnam observations on R2")
    cache.mkdir(parents=True, exist_ok=True)
    (cache / ".s4-vietnam-cache").touch()
    write_idempotent_partitions(frame, cache)
    pm = frame.dropna(subset=["pm25_ug_m3"])
    print(f"{len(runs)} snapshots, {raw} rows, {len(frame)} unique station-hours")
    print(
        f"PM2.5: {len(pm)} observations, {pm.station_id.nunique()} stations, latest {pm.event_time.max()}"
    )


def inventory():
    pages = (
        create_s3_client()
        .get_paginator("list_objects_v2")
        .paginate(Bucket=os.environ["SHARED_S3_BUCKET"], Prefix=DEFAULT_R2_PREFIX + "/")
    )
    return frozenset(
        (obj["Key"], obj["ETag"])
        for page in pages
        for obj in page.get("Contents", [])
        if obj["Key"].endswith(("/run_summary.json", "/observations.parquet"))
    )


class HourlyMonitor:
    """Poll for changed snapshots, retry forecasts while their target hour is open."""

    def __init__(self, cache, url, interval):
        check_cache(cache)
        cache.mkdir(parents=True, exist_ok=True)
        (cache / ".s4-vietnam-cache").touch()
        self.cache = cache
        self.capture = Capture(cache / "live-captures.jsonl", url)
        self.interval = interval
        self.next_poll = 0
        self.last = None

    def tick(self):
        if time.monotonic() < self.next_poll:
            return True
        self.next_poll = time.monotonic() + self.interval
        try:
            current = inventory()
            if current != self.last:
                sync(self.cache)
                self.last = current
            hour = closed_hour()
            frame = read_window(self.cache, hour)
            if (
                frame is None
                or not frame.loc[frame.event_time.eq(hour), "pm25_ug_m3"].notna().any()
            ):
                logging.info("Waiting for PM2.5 for %s", hour)
                return True
            before = len(self.capture.seen)
            failures = self.capture.run(frame, hour)
            logging.info(
                "%s: %d new forecasts, %d errors", hour, len(self.capture.seen) - before, failures
            )
            return failures == 0
        except Exception as exc:
            # Do not print credentials, signed URLs or raw HTTP payloads.
            logging.warning(
                "Vietnam monitoring cycle failed (%s). Keeping cache.", type(exc).__name__
            )
            return False


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    sync(args.cache)
