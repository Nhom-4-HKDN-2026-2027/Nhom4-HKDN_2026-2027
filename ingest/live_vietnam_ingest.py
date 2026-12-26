"""CLI entrypoint and hourly cycle orchestrator for live Vietnam ingestion.

Delegates API calls and rate limiting to ``ingest.live_vietnam_client``, schema
normalization / storage / R2 deduplication to ``ingest.live_vietnam_storage``, and
48-hour R2 operational reporting to ``ingest.live_vietnam_report``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import time
from collections.abc import Callable, Collection
from pathlib import Path
from typing import Any

import pandas as pd
import requests

from ingest.live_vietnam_client import (
    DEFAULT_MAX_REQUESTS_PER_MINUTE,
    OPENAQ_QUOTA_PER_MINUTE,
    OPENMETEO_FORECAST_URL,
    SlidingWindowRateLimiter,
    StationTarget,
    _format_utc,
    _request_json_with_retry,
    _utc_now,
    discover_vietnam_stations,
    fetch_station_live_pm25,
    fetch_station_live_weather,
)
from ingest.live_vietnam_report import (
    DEFAULT_REPORT_HOURS,
    format_report_markdown,
    generate_ingest_report,
)
from ingest.live_vietnam_storage import (
    DEFAULT_MINIO_PREFIX,
    DEFAULT_OUTPUT_DIR,
    DEFAULT_R2_PREFIX,
    LiveIngestRunSummary,
    build_live_hourly_batch,
    deduplicate_observations,
    sanitize_physical_bounds,
    upload_run_to_r2,
    upload_to_minio,
    write_idempotent_partitions,
)

logger = logging.getLogger(__name__)

DEFAULT_LOOKBACK_HOURS = 6
DEFAULT_INTERVAL_SECONDS = 3600
HTTP_BUDGET_SECONDS = 600

__all__ = [
    "DEFAULT_INTERVAL_SECONDS",
    "DEFAULT_LOOKBACK_HOURS",
    "DEFAULT_MAX_REQUESTS_PER_MINUTE",
    "DEFAULT_MINIO_PREFIX",
    "DEFAULT_OUTPUT_DIR",
    "DEFAULT_R2_PREFIX",
    "DEFAULT_REPORT_HOURS",
    "LiveIngestRunSummary",
    "OPENAQ_QUOTA_PER_MINUTE",
    "OPENMETEO_FORECAST_URL",
    "SlidingWindowRateLimiter",
    "StationTarget",
    "_request_json_with_retry",
    "build_live_hourly_batch",
    "build_parser",
    "deduplicate_observations",
    "discover_vietnam_stations",
    "fetch_station_live_pm25",
    "fetch_station_live_weather",
    "format_report_markdown",
    "generate_ingest_report",
    "main",
    "run_live_ingest_cycle",
    "sanitize_physical_bounds",
    "write_idempotent_partitions",
]


def run_live_ingest_cycle(
    *,
    api_key: str,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    lookback_hours: int = DEFAULT_LOOKBACK_HOURS,
    max_requests_per_minute: int = DEFAULT_MAX_REQUESTS_PER_MINUTE,
    now_utc: pd.Timestamp | None = None,
    station_ids: Collection[str] | None = None,
    refresh_catalog: bool = False,
    upload_minio: bool = False,
    minio_prefix: str = DEFAULT_MINIO_PREFIX,
    upload_r2: bool = False,
    r2_prefix: str = DEFAULT_R2_PREFIX,
    r2_client: Any = None,
    r2_bucket: str | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
    session: Any = requests,
    rate_limiter: SlidingWindowRateLimiter | None = None,
) -> LiveIngestRunSummary:
    """Execute one hourly Vietnam ingestion cycle and persist results idempotently."""
    if not api_key or not api_key.strip():
        raise ValueError("OPENAQ_API_KEY is required for live Vietnam ingestion")
    if lookback_hours < 1:
        raise ValueError("lookback_hours must be >= 1")

    t0 = time.monotonic()
    ref_now = _utc_now() if now_utc is None else pd.Timestamp(now_utc).tz_convert("UTC")
    window_end = ref_now.floor("h")
    window_start = window_end - pd.Timedelta(hours=lookback_hours)
    run_id = ref_now.strftime("%Y%m%dT%H%M%SZ")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rate_limiter = rate_limiter or SlidingWindowRateLimiter(
        max_requests=max_requests_per_minute,
        period_seconds=60.0,
        sleep_fn=sleep_fn,
    )
    rate_limiter.deadline = t0 + HTTP_BUDGET_SECONDS
    initial_requests = rate_limiter.total_acquired
    failed_calls: list[dict[str, Any]] = []

    stations = discover_vietnam_stations(
        api_key,
        rate_limiter=rate_limiter,
        output_dir=output_dir,
        now_utc=ref_now,
        refresh_catalog=refresh_catalog,
        station_ids=station_ids,
        failed_calls=failed_calls,
        sleep_fn=sleep_fn,
        session=session,
    )
    if not stations:
        raise RuntimeError("No active Hanoi/HCMC PM2.5 stations discovered from OpenAQ")

    pm25_frames: list[pd.DataFrame] = []
    weather_frames: list[pd.DataFrame] = []

    for station in stations:
        try:
            pm_df = fetch_station_live_pm25(
                station,
                api_key,
                window_start=window_start,
                window_end=window_end,
                rate_limiter=rate_limiter,
                sleep_fn=sleep_fn,
                session=session,
            )
            pm25_frames.append(pm_df)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            AttributeError,
            OverflowError,
        ) as exc:
            failed_calls.append(
                {
                    "source": "openaq",
                    "station_id": station.station_id,
                    "sensor_id": station.sensor_id,
                    "error_type": type(exc).__name__,
                    "message": "Hourly request failed",
                }
            )
            logger.warning(
                "OpenAQ hourly pull failed for station %s (%s): %s",
                station.station_id,
                station.city,
                type(exc).__name__,
            )

        try:
            wx_df = fetch_station_live_weather(
                station,
                window_start=window_start,
                window_end=window_end,
                now_utc=ref_now,
                rate_limiter=rate_limiter,
                sleep_fn=sleep_fn,
                session=session,
            )
            weather_frames.append(wx_df)
        except (
            requests.RequestException,
            ValueError,
            KeyError,
            TypeError,
            RuntimeError,
            AttributeError,
            OverflowError,
        ) as exc:
            failed_calls.append(
                {
                    "source": "openmeteo",
                    "station_id": station.station_id,
                    "error_type": type(exc).__name__,
                    "message": "Hourly request failed",
                }
            )
            logger.warning(
                "Open-Meteo hourly pull failed for station %s (%s): %s",
                station.station_id,
                station.city,
                type(exc).__name__,
            )

    batch = build_live_hourly_batch(
        stations,
        pm25_frames,
        weather_frames,
        window_start=window_start,
        window_end=window_end,
    )

    missing_hours_by_station: dict[str, list[str]] = {}
    for station in stations:
        st_rows = batch.loc[batch["station_id"] == station.station_id]
        missing_ts = st_rows.loc[st_rows["pm25_ug_m3"].isna(), "event_time"]
        missing_list = [_format_utc(ts) for ts in missing_ts]
        if missing_list:
            missing_hours_by_station[station.station_id] = missing_list

    if missing_hours_by_station:
        total_missing = sum(len(v) for v in missing_hours_by_station.values())
        logger.warning(
            "Missing PM2.5 observations in [%s, %s): %d station-hours across %d/%d stations",
            _format_utc(window_start),
            _format_utc(window_end),
            total_missing,
            len(missing_hours_by_station),
            len(stations),
        )

    updated_partitions = write_idempotent_partitions(batch, output_dir)
    duration_sec = round(time.monotonic() - t0, 3)
    valid_pm25 = int(batch["pm25_ug_m3"].notna().sum())
    missing_pm25 = int(batch["pm25_ug_m3"].isna().sum())
    rows_per_hour = round(len(batch) / float(lookback_hours), 3)

    summary_dict: dict[str, Any] = {
        "run_id": run_id,
        "run_at_utc": _format_utc(ref_now),
        "window_start_utc": _format_utc(window_start),
        "window_end_utc": _format_utc(window_end),
        "stations_count": len(stations),
        "stations": [s.station_id for s in stations],
        "hours_in_window": lookback_hours,
        "rows_written": len(batch),
        "rows_per_hour": rows_per_hour,
        "valid_pm25_rows": valid_pm25,
        "missing_pm25_rows": missing_pm25,
        "missing_hours_by_station": missing_hours_by_station,
        "failed_calls_count": len(failed_calls),
        "failed_calls": failed_calls,
        "requests_made": rate_limiter.total_acquired - initial_requests,
        "duration_seconds": duration_sec,
        "partitions_updated": [str(p.relative_to(output_dir)) for p in updated_partitions],
        "r2_keys_uploaded": [],
    }

    if upload_r2:
        r2_keys = upload_run_to_r2(
            batch,
            summary_dict,
            r2_prefix=r2_prefix,
            s3_client=r2_client,
            bucket=r2_bucket,
        )
        summary_dict["r2_keys_uploaded"] = r2_keys

    runs_log_path = output_dir / "ingest_runs.jsonl"
    with runs_log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(summary_dict) + "\n")

    if upload_minio:
        upload_to_minio(updated_partitions, runs_log_path, minio_prefix=minio_prefix)

    summary = LiveIngestRunSummary(**summary_dict)
    logger.info(
        "Live Vietnam ingest complete [%s, %s): %d stations, %d rows (%.1f rows/h), "
        "%d valid PM2.5, %d missing PM2.5, %d failed calls, %d HTTP requests in %.2fs",
        summary.window_start_utc,
        summary.window_end_utc,
        summary.stations_count,
        summary.rows_written,
        summary.rows_per_hour,
        summary.valid_pm25_rows,
        summary.missing_pm25_rows,
        summary.failed_calls_count,
        summary.requests_made,
        summary.duration_seconds,
    )
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Pull live hourly OpenAQ v3 PM2.5 and Open-Meteo Forecast weather for "
            "Hanoi and HCMC stations into the 8-column CONTRACTS.md raw store."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--once",
        action="store_true",
        help="Execute one hourly ingestion pull and exit (default mode).",
    )
    mode.add_argument(
        "--daemon",
        action="store_true",
        help="Run continuously, executing one pull every --interval-seconds.",
    )
    mode.add_argument(
        "--report",
        action="store_true",
        help="Aggregate R2 snapshots (deduplicated by station_id, event_time) and print report.",
    )
    parser.add_argument(
        "--interval-seconds",
        type=int,
        default=DEFAULT_INTERVAL_SECONDS,
        help=f"Seconds between pulls in --daemon mode (default: {DEFAULT_INTERVAL_SECONDS}).",
    )
    parser.add_argument(
        "--lookback-hours",
        type=int,
        default=DEFAULT_LOOKBACK_HOURS,
        help=f"Trailing whole UTC hours to pull idempotently (default: {DEFAULT_LOOKBACK_HOURS}).",
    )
    parser.add_argument(
        "--max-requests-per-minute",
        type=int,
        default=DEFAULT_MAX_REQUESTS_PER_MINUTE,
        help="Max HTTP requests per minute, capped at 59 (default: 50).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Local directory for partitioned Parquet and ingest_runs.jsonl.",
    )
    parser.add_argument(
        "--station-ids",
        nargs="+",
        help="Optional explicit OpenAQ location IDs to pull.",
    )
    parser.add_argument(
        "--refresh-catalog",
        action="store_true",
        help="Force refreshing the cached OpenAQ Hanoi/HCMC station catalog.",
    )
    parser.add_argument(
        "--upload-minio",
        action="store_true",
        help="Upload updated Parquet partitions and run log to MinIO s3://raw/<minio-prefix>/.",
    )
    parser.add_argument(
        "--minio-prefix",
        default=DEFAULT_MINIO_PREFIX,
        help=f"MinIO prefix inside bucket 'raw' (default: {DEFAULT_MINIO_PREFIX}).",
    )
    parser.add_argument(
        "--upload-r2",
        action="store_true",
        help="Upload immutable per-run Parquet and summary JSON to Cloudflare R2.",
    )
    parser.add_argument(
        "--r2-prefix",
        default=DEFAULT_R2_PREFIX,
        help=f"Object prefix in Cloudflare R2 bucket (default: {DEFAULT_R2_PREFIX}).",
    )
    parser.add_argument(
        "--hours",
        type=int,
        default=DEFAULT_REPORT_HOURS,
        help=f"Trailing hours to summarize with --report (default: {DEFAULT_REPORT_HOURS}).",
    )
    report_source = parser.add_mutually_exclusive_group()
    report_source.add_argument(
        "--from-r2",
        action="store_true",
        help="Read run snapshots from Cloudflare R2 for --report (default behavior).",
    )
    report_source.add_argument(
        "--from-local",
        action="store_true",
        help="Read local --output-dir partitions instead of Cloudflare R2 for --report.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit JSON instead of Markdown when running --report.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.report:
        report = generate_ingest_report(
            output_dir=args.output_dir,
            hours=args.hours,
            from_r2=not args.from_local,
            r2_prefix=args.r2_prefix,
        )
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(format_report_markdown(report))
        return 0

    api_key = os.environ.get("OPENAQ_API_KEY", "").strip()
    if not api_key:
        parser.error("OPENAQ_API_KEY environment variable is required")
    if not (1 <= args.max_requests_per_minute < OPENAQ_QUOTA_PER_MINUTE):
        parser.error(
            f"--max-requests-per-minute must be between 1 and {OPENAQ_QUOTA_PER_MINUTE - 1}"
        )
    if args.lookback_hours < 1:
        parser.error("--lookback-hours must be >= 1")
    if args.daemon and args.interval_seconds < 60:
        parser.error("--interval-seconds must be >= 60 in --daemon mode")

    limiter = SlidingWindowRateLimiter(args.max_requests_per_minute)
    while True:
        cycle_started = time.monotonic()
        try:
            run_live_ingest_cycle(
                api_key=api_key,
                rate_limiter=limiter,
                output_dir=args.output_dir,
                lookback_hours=args.lookback_hours,
                max_requests_per_minute=args.max_requests_per_minute,
                station_ids=args.station_ids,
                refresh_catalog=args.refresh_catalog,
                upload_minio=args.upload_minio,
                minio_prefix=args.minio_prefix,
                upload_r2=args.upload_r2,
                r2_prefix=args.r2_prefix,
            )
        except Exception as exc:
            logger.error("Ingestion cycle failed (%s)", type(exc).__name__)
            if not args.daemon:
                return 1

        if not args.daemon:
            return 0
        elapsed = time.monotonic() - cycle_started
        sleep_sec = max(1.0, float(args.interval_seconds) - elapsed)
        logger.info("Daemon sleeping %.1fs until next hourly pull", sleep_sec)
        time.sleep(sleep_sec)


if __name__ == "__main__":
    raise SystemExit(main())
