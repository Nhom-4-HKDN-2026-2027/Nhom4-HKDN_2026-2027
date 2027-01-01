"""Local Parquet storage and Cloudflare R2 upload for News Agent."""

from __future__ import annotations

import os
from datetime import UTC
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from ingest.calendar_contract import validate_calendar_table
from scripts.shared_data import create_s3_client, object_exists

LOCAL_ROOT = Path("data/raw/calendar/news_agent")
R2_PREFIX = "raw/calendar/news_agent"


def save_calendar_parquet(
    frame: pd.DataFrame,
    output_root: Path = LOCAL_ROOT,
) -> Path | None:
    """Validate and save one scan result as a timestamped Parquet file."""
    if frame.empty:
        return None

    validated = validate_calendar_table(frame.copy(), allow_empty=False)

    fetched_times = pd.to_datetime(
        validated["fetched_at_utc"],
        utc=True,
        errors="coerce",
    )

    if fetched_times.isna().any():
        raise ValueError("All fetched_at_utc values must be valid UTC timestamps")

    latest_fetch = fetched_times.max().to_pydatetime().astimezone(UTC)
    vietnam_time = latest_fetch.astimezone(ZoneInfo("Asia/Ho_Chi_Minh"))

    partition_date = vietnam_time.strftime("%Y-%m-%d")
    filename_timestamp = latest_fetch.strftime("%Y%m%dT%H%M%S%fZ")

    partition_dir = output_root / f"dt={partition_date}"
    partition_dir.mkdir(parents=True, exist_ok=True)

    output_path = partition_dir / f"events_{filename_timestamp}.parquet"

    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {output_path}")

    validated.to_parquet(output_path, index=False)

    return output_path


def upload_calendar_parquet(
    file_path: Path,
    bucket: str | None = None,
) -> str:
    """Upload a local News Agent Parquet file to Cloudflare R2."""
    file_path = Path(file_path)

    if not file_path.is_file():
        raise FileNotFoundError(f"Parquet file not found: {file_path}")

    bucket_name = bucket or os.getenv("SHARED_S3_BUCKET")
    if not bucket_name:
        raise ValueError("SHARED_S3_BUCKET is not configured")

    partition_name = file_path.parent.name
    if not partition_name.startswith("dt="):
        raise ValueError("Parquet file must be inside a dt=YYYY-MM-DD directory")

    object_key = f"{R2_PREFIX}/{partition_name}/{file_path.name}"

    s3_client = create_s3_client()

    if object_exists(s3_client, bucket_name, object_key):
        raise FileExistsError(f"Refusing to overwrite existing R2 object: {object_key}")

    s3_client.upload_file(str(file_path), bucket_name, object_key)

    return object_key
