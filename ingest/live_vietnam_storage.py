"""Storage, schema normalization, and cross-run deduplication for live Vietnam data.

Assembles 8-column ``docs/CONTRACTS.md`` batches, persists idempotent local Parquet
partitions, uploads snapshots to MinIO or Cloudflare R2, and deduplicates overlapping
hourly snapshots by ``(station_id, event_time)`` when reading back from R2.
"""

from __future__ import annotations

import io
import json
import logging
import os
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from botocore.exceptions import ClientError

from ingest.feature_contract import FEATURE_COLUMNS, normalize_feature_table
from ingest.live_vietnam_client import StationTarget
from ingest.minio_storage import create_client, ensure_buckets
from ingest.pipeline_config import PROJECT_ROOT
from scripts.shared_data import create_s3_client, object_exists

logger = logging.getLogger(__name__)

DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "vietnam_live"
DEFAULT_MINIO_PREFIX = "vietnam_live"
DEFAULT_R2_PREFIX = "raw/vietnam_live"


@dataclass(frozen=True)
class LiveIngestRunSummary:
    """Structured audit record emitted after each hourly ingestion cycle."""

    run_id: str
    run_at_utc: str
    window_start_utc: str
    window_end_utc: str
    stations_count: int
    stations: list[str]
    hours_in_window: int
    rows_written: int
    rows_per_hour: float
    valid_pm25_rows: int
    missing_pm25_rows: int
    missing_hours_by_station: dict[str, list[str]]
    failed_calls_count: int
    failed_calls: list[dict[str, Any]]
    requests_made: int
    duration_seconds: float
    partitions_updated: list[str]
    r2_keys_uploaded: list[str]


def _empty_contract_frame() -> pd.DataFrame:
    empty = pd.DataFrame(columns=FEATURE_COLUMNS)
    empty["station_id"] = empty["station_id"].astype("string")
    empty["event_time"] = pd.to_datetime(empty["event_time"], utc=True)
    for col in FEATURE_COLUMNS[2:]:
        empty[col] = empty[col].astype(float)
    return empty


def _atomic_write_parquet(frame: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    frame.to_parquet(tmp_path, index=False, compression="snappy")
    tmp_path.replace(target_path)


def sanitize_physical_bounds(frame: pd.DataFrame) -> pd.DataFrame:
    """Replace non-finite or physically invalid readings with NaN per CONTRACTS.md §1.3."""
    cleaned = frame.copy()
    rules: dict[str, Callable[[pd.Series], pd.Series]] = {
        "pm25_ug_m3": lambda s: s < 0.0,
        "temperature_c": lambda s: (s < -90.0) | (s > 70.0),
        "relative_humidity_pct": lambda s: (s < 0.0) | (s > 100.0),
        "wind_speed_m_s": lambda s: s < 0.0,
        "wind_direction_deg": lambda s: (s < 0.0) | (s > 360.0),
        "precipitation_mm": lambda s: s < 0.0,
    }
    for col in FEATURE_COLUMNS[2:]:
        series = pd.to_numeric(cleaned[col], errors="coerce").astype(float)
        inf_mask = np.isinf(series)
        if inf_mask.any():
            logger.warning("Sanitized %d non-finite values in %s to NaN", int(inf_mask.sum()), col)
            series = series.mask(inf_mask, np.nan)
        rule = rules.get(col)
        if rule is not None:
            bad_mask = series.notna() & rule(series)
            if bad_mask.any():
                logger.warning(
                    "Sanitized %d out-of-range values in %s to NaN", int(bad_mask.sum()), col
                )
                series = series.mask(bad_mask, np.nan)
        cleaned[col] = series
    return cleaned


def _merge_frames_prefer_newer(existing: pd.DataFrame, incoming: pd.DataFrame) -> pd.DataFrame:
    """Idempotently upsert ``incoming`` over ``existing`` on ``(station_id, event_time)``."""
    norm_existing = normalize_feature_table(existing)
    norm_incoming = normalize_feature_table(incoming)
    if norm_existing.empty:
        return norm_incoming
    if norm_incoming.empty:
        return norm_existing

    idx_cols = ["station_id", "event_time"]
    combined = norm_incoming.set_index(idx_cols).combine_first(norm_existing.set_index(idx_cols))
    return normalize_feature_table(combined.reset_index())


def deduplicate_observations(frames: Sequence[pd.DataFrame]) -> pd.DataFrame:
    """Deduplicate chronologically ordered snapshot frames on ``(station_id, event_time)``.

    Each hourly run pulls a trailing lookback window (e.g. 6 hours), so adjacent R2
    snapshots contain overlapping ``(station_id, event_time)`` rows. Merging oldest to
    newest with ``combine_first`` guarantees:
    - Every ``(station_id, event_time)`` key appears once in the returned table.
    - Late-arriving non-null observations in newer runs backfill prior ``NaN`` cells.
    - Transient ``NaN`` values in a later run never erase valid measurements already stored.
    """
    non_empty = [df for df in frames if df is not None and not df.empty]
    if not non_empty:
        return _empty_contract_frame()

    acc = normalize_feature_table(non_empty[0])
    for incoming in non_empty[1:]:
        acc = _merge_frames_prefer_newer(acc, incoming)
    return acc


def build_live_hourly_batch(
    stations: list[StationTarget],
    pm25_frames: list[pd.DataFrame],
    weather_frames: list[pd.DataFrame],
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
) -> pd.DataFrame:
    """Assemble and validate the 8-column CONTRACTS.md batch over the expected station-hour grid."""
    hours = pd.date_range(
        start=window_start,
        end=window_end - pd.Timedelta(hours=1),
        freq="1h",
        tz="UTC",
    )
    if not stations or hours.empty:
        return _empty_contract_frame()

    grid = pd.MultiIndex.from_product(
        [[s.station_id for s in stations], hours],
        names=["station_id", "event_time"],
    ).to_frame(index=False)

    non_empty_pm = [df for df in pm25_frames if not df.empty]
    if non_empty_pm:
        pm = pd.concat(non_empty_pm, ignore_index=True)
        pm = pm.drop_duplicates(subset=["station_id", "event_time"], keep="last")
    else:
        pm = pd.DataFrame(columns=["station_id", "event_time", "pm25_ug_m3"])

    non_empty_wx = [df for df in weather_frames if not df.empty]
    if non_empty_wx:
        wx = pd.concat(non_empty_wx, ignore_index=True)
        wx = wx.drop_duplicates(subset=["station_id", "event_time"], keep="last")
    else:
        wx = pd.DataFrame(columns=["station_id", "event_time", *FEATURE_COLUMNS[3:]])

    merged = grid.merge(pm, on=["station_id", "event_time"], how="left").merge(
        wx, on=["station_id", "event_time"], how="left"
    )
    sanitized = sanitize_physical_bounds(merged[FEATURE_COLUMNS])
    return normalize_feature_table(sanitized)


def write_idempotent_partitions(batch: pd.DataFrame, output_dir: Path) -> list[Path]:
    """Upsert normalized 8-column observations into ``date=YYYY-MM-DD/data.parquet`` partitions."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if batch.empty:
        return []

    normalized = normalize_feature_table(batch)
    date_keys = normalized["event_time"].dt.strftime("%Y-%m-%d")
    updated_paths: list[Path] = []
    for date_str in sorted(date_keys.unique()):
        part_frame = normalized.loc[date_keys == date_str].reset_index(drop=True)
        part_path = output_dir / f"date={date_str}" / "data.parquet"
        if part_path.is_file():
            existing = pd.read_parquet(part_path)
            part_frame = deduplicate_observations([existing, part_frame])
        _atomic_write_parquet(part_frame, part_path)
        updated_paths.append(part_path)
    return updated_paths


def upload_to_minio(
    updated_partitions: list[Path],
    runs_log_path: Path,
    *,
    minio_prefix: str,
) -> list[str]:
    """Upload updated local date partitions and run audit log to MinIO ``s3://raw/``."""
    client = create_client()
    ensure_buckets(client, ("raw",))
    prefix = minio_prefix.strip("/")
    uploaded: list[str] = []
    for part_path in updated_partitions:
        rel = f"{part_path.parent.name}/{part_path.name}"
        key = f"{prefix}/{rel}" if prefix else rel
        if object_exists(client, "raw", key):
            continue
        client.upload_file(str(part_path), "raw", key)
        uploaded.append(key)
    if runs_log_path.is_file():
        log_key = f"{prefix}/ingest_runs.jsonl" if prefix else "ingest_runs.jsonl"
        client.upload_file(str(runs_log_path), "raw", log_key)
        uploaded.append(log_key)
    return uploaded


def upload_run_to_r2(
    batch: pd.DataFrame,
    summary_dict: dict[str, Any],
    *,
    r2_prefix: str,
    s3_client: Any = None,
    bucket: str | None = None,
) -> list[str]:
    """Upload immutable per-run Parquet + JSON summary to Cloudflare R2 without overwriting."""
    client = s3_client or create_s3_client()
    target_bucket = bucket or os.environ["SHARED_S3_BUCKET"]
    prefix = r2_prefix.strip("/")
    base_id = summary_dict["run_id"]

    month = datetime.strptime(base_id, "%Y%m%dT%H%M%SZ").strftime("%Y-%m")
    parquet = batch.to_parquet(index=False, compression="snappy")
    suffix = 0
    while True:
        run_slug = base_id if suffix == 0 else f"{base_id}-{suffix}"
        folder = f"{prefix}/{month}/runs/run={run_slug}"
        obs_key = f"{folder}/observations.parquet"
        sum_key = f"{folder}/run_summary.json"
        suffix += 1
        if object_exists(client, target_bucket, sum_key):
            continue
        try:
            client.put_object(Bucket=target_bucket, Key=obs_key, Body=parquet, IfNoneMatch="*")
        except ClientError as exc:
            if (
                exc.response.get("Error", {}).get("Code") == "PreconditionFailed"
                or exc.response.get("ResponseMetadata", {}).get("HTTPStatusCode") == 412
            ):
                continue
            raise
        uploaded_keys = [obs_key, sum_key]
        summary = {**summary_dict, "r2_keys_uploaded": uploaded_keys}
        client.put_object(
            Bucket=target_bucket, Key=sum_key, Body=json.dumps(summary).encode(), IfNoneMatch="*"
        )
        return uploaded_keys


def _r2_run_sort_key(key: str) -> tuple[str, int, str]:
    """Sort ``.../runs/run=<YYYYMMDDTHHMMSSZ>[-<n>]/...`` chronologically with numeric suffixes."""
    marker = "/runs/run="
    idx = key.find(marker)
    if idx == -1:
        return ("", 0, key)
    rest = key[idx + len(marker) :]
    run_token = rest.split("/", 1)[0]
    if "-" in run_token:
        base_ts, suffix_str = run_token.split("-", 1)
        if suffix_str.isdigit():
            return (base_ts, int(suffix_str), key)
    return (run_token, 0, key)


def load_local_observations_and_runs(
    output_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    """Load local ``date=*/data.parquet`` partitions and ``ingest_runs.jsonl``."""
    output_dir = Path(output_dir)
    part_files = sorted(output_dir.glob("date=*/data.parquet"))
    frames = [pd.read_parquet(part) for part in part_files]
    raw_rows = sum(len(df) for df in frames)
    obs = deduplicate_observations(frames)

    runs: list[dict[str, Any]] = []
    runs_log = output_dir / "ingest_runs.jsonl"
    if runs_log.is_file():
        for line in runs_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                runs.append(json.loads(line))
    return obs, runs, raw_rows


def load_r2_observations_and_runs(
    *,
    r2_prefix: str = DEFAULT_R2_PREFIX,
    s3_client: Any = None,
    bucket: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]], int]:
    """Load complete monthly and legacy R2 snapshot pairs in chronological order."""
    client = s3_client or create_s3_client()
    target_bucket = bucket or os.environ["SHARED_S3_BUCKET"]
    runs_prefix = f"{r2_prefix.strip('/')}/"

    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=target_bucket, Prefix=runs_prefix):
        for obj in page.get("Contents", []):
            key = str(obj["Key"])
            if "/runs/run=" in key and key.endswith(("/observations.parquet", "/run_summary.json")):
                keys.append(key)
    # The summary is written last. A failed second PUT leaves an incomplete snapshot.
    folders: dict[str, set[str]] = {}
    for key in keys:
        folder, name = key.rsplit("/", 1)
        folders.setdefault(folder, set()).add(name)
    complete = [folder for folder, names in folders.items() if len(names) == 2]
    if len(complete) != len(folders):
        logger.warning("Skipping %d incomplete R2 snapshots", len(folders) - len(complete))

    frames: list[pd.DataFrame] = []
    runs: list[dict[str, Any]] = []

    def read_object(key: str) -> bytes:
        return client.get_object(Bucket=target_bucket, Key=key)["Body"].read()

    for folder in sorted(complete, key=_r2_run_sort_key):
        frames.append(pd.read_parquet(io.BytesIO(read_object(f"{folder}/observations.parquet"))))
        runs.append(json.loads(read_object(f"{folder}/run_summary.json")))

    raw_rows = sum(len(df) for df in frames)
    obs = deduplicate_observations(frames)
    return obs, runs, raw_rows
