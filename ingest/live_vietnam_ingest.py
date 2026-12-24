"""Hourly live Vietnam ingestion job (OpenAQ v3 PM2.5 + Open-Meteo Forecast weather).

Pulls active Hanoi and Ho Chi Minh City stations on an hourly schedule, enforces
OpenAQ's < 60 requests/minute quota with sliding-window pacing and retry backoff,
logs missing hours and failed API calls without crashing the job, writes idempotent
8-column Parquet partitions matching ``docs/CONTRACTS.md``, and generates 48-hour
operational reports (local or from Cloudflare R2).
"""

from __future__ import annotations

import argparse
import io
import json
import logging
import os
import tempfile
import time
from collections import deque
from collections.abc import Callable, Collection, Mapping
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from ingest.feature_contract import FEATURE_COLUMNS, normalize_feature_table
from ingest.fetch_openaq import (
    OPENAQ_BASE_URL,
    PM25_PARAMETER_ID,
    VIETNAM_COUNTRY_ISO,
    _infer_city,
    _parse_city_bboxes,
    default_city_bboxes,
)
from ingest.minio_storage import create_client, ensure_buckets
from ingest.pipeline_config import PROJECT_ROOT
from scripts.shared_data import create_s3_client, object_exists

logger = logging.getLogger(__name__)

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_HOURLY_VARS = (
    "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"
)
OPENAQ_QUOTA_PER_MINUTE = 60
DEFAULT_MAX_REQUESTS_PER_MINUTE = 50
DEFAULT_LOOKBACK_HOURS = 6
DEFAULT_INTERVAL_SECONDS = 3600
DEFAULT_REPORT_HOURS = 48
DEFAULT_CATALOG_TTL_HOURS = 24.0
DEFAULT_RECENCY_DAYS = 30
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "raw" / "vietnam_live"
DEFAULT_MINIO_PREFIX = "vietnam_live"
DEFAULT_R2_PREFIX = "raw/vietnam_live"
VALID_PM25_UNITS = {"µg/m³", "μg/m³", "ug/m3"}


@dataclass(frozen=True)
class StationTarget:
    """Active Vietnam PM2.5 monitoring station tracked by live hourly ingestion."""

    city: str
    station_id: str
    station_name: str
    sensor_id: int
    latitude: float
    longitude: float
    datetime_last: str | None = None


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


class SlidingWindowRateLimiter:
    """Pace outbound HTTP requests strictly below ``max_requests`` per ``period_seconds``."""

    def __init__(
        self,
        max_requests: int = DEFAULT_MAX_REQUESTS_PER_MINUTE,
        period_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (1 <= int(max_requests) <= OPENAQ_QUOTA_PER_MINUTE):
            raise ValueError(
                f"max_requests must be between 1 and {OPENAQ_QUOTA_PER_MINUTE}, got {max_requests}"
            )
        if period_seconds <= 0:
            raise ValueError(f"period_seconds must be > 0, got {period_seconds}")
        self.max_requests = int(max_requests)
        self.period_seconds = float(period_seconds)
        self._clock = clock
        self._sleep = sleep_fn
        self._timestamps: deque[float] = deque()
        self.total_acquired = 0

    def acquire(self) -> None:
        """Block if needed until a request slot is available in the sliding window."""
        now = self._clock()
        cutoff = now - self.period_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

        if len(self._timestamps) >= self.max_requests:
            wait_sec = self.period_seconds - (now - self._timestamps[0])
            if wait_sec > 0:
                self._sleep(wait_sec)
            now = self._clock()
            cutoff = now - self.period_seconds
            while self._timestamps and self._timestamps[0] <= cutoff:
                self._timestamps.popleft()

        self._timestamps.append(now)
        self.total_acquired += 1


def _utc_now() -> pd.Timestamp:
    return pd.Timestamp(datetime.now(UTC))


def _format_utc(ts: pd.Timestamp) -> str:
    return pd.Timestamp(ts).tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_bytes(data: bytes, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    tmp_path.write_bytes(data)
    tmp_path.replace(target_path)


def _atomic_write_parquet(frame: pd.DataFrame, target_path: Path) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    frame.to_parquet(tmp_path, index=False, compression="snappy")
    tmp_path.replace(target_path)


def _parse_retry_wait_seconds(resp: requests.Response, url: str) -> float:
    raw_reset = resp.headers.get("Retry-After")
    if raw_reset is None and url.startswith(OPENAQ_BASE_URL + "/"):
        raw_reset = resp.headers.get("x-ratelimit-reset")
    if raw_reset is None:
        return 60.0
    try:
        return max(1.0, float(raw_reset))
    except ValueError:
        try:
            return max(1.0, parsedate_to_datetime(raw_reset).timestamp() - time.time())
        except (TypeError, ValueError, OverflowError):
            return 60.0


def _request_json_with_retry(
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, Any],
    rate_limiter: SlidingWindowRateLimiter,
    timeout: int = 30,
    max_retries: int = 4,
    sleep_fn: Callable[[float], None] = time.sleep,
    session: Any = requests,
) -> dict[str, Any]:
    """Execute rate-limited HTTP GET with bounded exponential backoff on 429/5xx/timeouts."""
    if max_retries < 1:
        raise ValueError("max_retries must be >= 1")

    last_exc: Exception | None = None
    for attempt in range(1, max_retries + 1):
        rate_limiter.acquire()
        try:
            resp = session.get(url, headers=headers, params=params, timeout=timeout)
        except (requests.exceptions.Timeout, requests.exceptions.ConnectionError) as exc:
            last_exc = exc
            if attempt == max_retries:
                raise
            backoff = float(2**attempt)
            logger.warning(
                "Transient network error on %s (%s, attempt %d/%d); sleeping %.1fs",
                url,
                type(exc).__name__,
                attempt,
                max_retries,
                backoff,
            )
            sleep_fn(backoff)
            continue

        if resp.status_code == 429:
            if attempt == max_retries:
                resp.raise_for_status()
            wait_sec = _parse_retry_wait_seconds(resp, url)
            logger.warning(
                "HTTP 429 rate limit on %s (attempt %d/%d); sleeping %.1fs",
                url,
                attempt,
                max_retries,
                wait_sec,
            )
            sleep_fn(wait_sec)
            continue

        if resp.status_code in {500, 502, 503, 504} and attempt < max_retries:
            backoff = float(2**attempt)
            logger.warning(
                "Server error HTTP %d on %s (attempt %d/%d); sleeping %.1fs",
                resp.status_code,
                url,
                attempt,
                max_retries,
                backoff,
            )
            sleep_fn(backoff)
            continue

        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, dict):
            raise ValueError(f"Expected JSON object from {url}")
        return payload

    raise RuntimeError(f"Exhausted {max_retries} retries for {url}") from last_exc


def _pick_sensor_id(pm25_sensors: list[dict[str, Any]]) -> int:
    def _sort_key(sensor: dict[str, Any]) -> tuple[pd.Timestamp, int, int]:
        dt_last_raw = (sensor.get("datetimeLast") or {}).get("utc")
        dt_last = pd.to_datetime(dt_last_raw, utc=True, errors="coerce")
        if pd.isna(dt_last):
            dt_last = pd.Timestamp.min.tz_localize("UTC")
        raw_count = pd.to_numeric(
            (sensor.get("coverage") or {}).get("observedCount"), errors="coerce"
        )
        obs_count = int(raw_count) if pd.notna(raw_count) and np.isfinite(raw_count) else 0
        return (dt_last, obs_count, int(sensor.get("id", 0)))

    best = sorted(pm25_sensors, key=_sort_key, reverse=True)[0]
    return int(best["id"])


def _load_cached_catalog(
    catalog_path: Path,
    *,
    now_utc: pd.Timestamp,
    max_age_hours: float | None,
) -> list[StationTarget] | None:
    if not catalog_path.is_file():
        return None
    try:
        payload = json.loads(catalog_path.read_text(encoding="utf-8"))
        fetched_at = pd.to_datetime(payload.get("fetched_at_utc"), utc=True, errors="raise")
        if max_age_hours is not None:
            age_hours = (now_utc - fetched_at).total_seconds() / 3600.0
            if age_hours > max_age_hours:
                return None
        stations = [StationTarget(**item) for item in payload.get("stations", [])]
        return stations or None
    except (OSError, ValueError, KeyError, TypeError):
        return None


def discover_vietnam_stations(
    api_key: str,
    *,
    rate_limiter: SlidingWindowRateLimiter,
    output_dir: Path | None = None,
    city_bboxes: Mapping[str, tuple[float, float, float, float]] | None = None,
    country_iso: str = VIETNAM_COUNTRY_ISO,
    now_utc: pd.Timestamp | None = None,
    recency_days: int = DEFAULT_RECENCY_DAYS,
    catalog_ttl_hours: float = DEFAULT_CATALOG_TTL_HOURS,
    refresh_catalog: bool = False,
    station_ids: Collection[str] | None = None,
    failed_calls: list[dict[str, Any]] | None = None,
    timeout: int = 30,
    sleep_fn: Callable[[float], None] = time.sleep,
    session: Any = requests,
) -> list[StationTarget]:
    """Discover active Hanoi & HCMC PM2.5 stations from OpenAQ v3 (with 24h local cache)."""
    ref_now = _utc_now() if now_utc is None else pd.Timestamp(now_utc).tz_convert("UTC")
    catalog_path = (Path(output_dir) / "stations_catalog.json") if output_dir else None
    filter_ids = {str(sid).strip() for sid in station_ids} if station_ids else None

    if catalog_path and not refresh_catalog:
        cached = _load_cached_catalog(
            catalog_path, now_utc=ref_now, max_age_hours=catalog_ttl_hours
        )
        if cached:
            if filter_ids:
                return [s for s in cached if s.station_id in filter_ids]
            return cached

    bboxes = default_city_bboxes() if city_bboxes is None else _parse_city_bboxes(city_bboxes)
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    discovered: list[StationTarget] = []
    seen_ids: set[int] = set()
    page = 1

    try:
        while True:
            payload = _request_json_with_retry(
                f"{OPENAQ_BASE_URL}/locations",
                headers=headers,
                params={
                    "iso": country_iso,
                    "parameters_id": PM25_PARAMETER_ID,
                    "limit": 1000,
                    "page": page,
                },
                rate_limiter=rate_limiter,
                timeout=timeout,
                sleep_fn=sleep_fn,
                session=session,
            )
            results = payload.get("results")
            if not isinstance(results, list):
                raise ValueError("OpenAQ /locations response missing results list")
            if not results:
                break

            for loc in results:
                loc_id = int(loc["id"])
                if loc_id in seen_ids:
                    continue
                coords = loc.get("coordinates") or {}
                lat_raw = coords.get("latitude")
                lon_raw = coords.get("longitude")
                if lat_raw is None or lon_raw is None:
                    continue
                lat = float(lat_raw)
                lon = float(lon_raw)
                if not (np.isfinite(lat) and np.isfinite(lon)):
                    continue

                city = _infer_city(lat, lon, loc.get("locality"), city_bboxes=bboxes)
                if city is None:
                    continue

                pm25_sensors = [
                    s
                    for s in (loc.get("sensors") or [])
                    if (s.get("parameter") or {}).get("id") == PM25_PARAMETER_ID
                    or (s.get("parameter") or {}).get("name") == "pm25"
                ]
                if not pm25_sensors:
                    continue

                seen_ids.add(loc_id)
                discovered.append(
                    StationTarget(
                        city=city,
                        station_id=str(loc_id),
                        station_name=str(loc.get("name") or loc_id).strip(),
                        sensor_id=_pick_sensor_id(pm25_sensors),
                        latitude=lat,
                        longitude=lon,
                        datetime_last=(loc.get("datetimeLast") or {}).get("utc"),
                    )
                )

            if len(results) < 1000:
                break
            page += 1
    except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
        if failed_calls is not None:
            failed_calls.append(
                {
                    "source": "openaq_locations",
                    "station_id": None,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
                }
            )
        logger.warning("OpenAQ station discovery failed (%s); checking stale cache", exc)
        if catalog_path:
            stale = _load_cached_catalog(catalog_path, now_utc=ref_now, max_age_hours=None)
            if stale:
                return [s for s in stale if s.station_id in filter_ids] if filter_ids else stale
        raise

    cutoff = ref_now - pd.Timedelta(days=recency_days)
    recent: list[StationTarget] = []
    for st in discovered:
        dt_last = pd.to_datetime(st.datetime_last, utc=True, errors="coerce")
        if pd.notna(dt_last) and dt_last >= cutoff:
            recent.append(st)

    selected = sorted(recent or discovered, key=lambda s: (s.city, int(s.station_id)))
    if catalog_path and selected:
        catalog_bytes = json.dumps(
            {
                "fetched_at_utc": _format_utc(ref_now),
                "stations": [asdict(s) for s in selected],
            },
            indent=2,
        ).encode("utf-8")
        _atomic_write_bytes(catalog_bytes, catalog_path)

    if filter_ids:
        selected = [s for s in selected if s.station_id in filter_ids]
    return selected


def fetch_station_live_pm25(
    station: StationTarget,
    api_key: str,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    rate_limiter: SlidingWindowRateLimiter,
    timeout: int = 30,
    sleep_fn: Callable[[float], None] = time.sleep,
    session: Any = requests,
) -> pd.DataFrame:
    """Fetch hourly PM2.5 readings from OpenAQ v3 for one station in ``[window_start, window_end)``."""
    headers = {"X-API-Key": api_key, "Accept": "application/json"}
    dt_from = _format_utc(window_start)
    dt_to = _format_utc(window_end)
    rows: list[dict[str, Any]] = []
    page = 1

    while True:
        payload = _request_json_with_retry(
            f"{OPENAQ_BASE_URL}/sensors/{station.sensor_id}/hours",
            headers=headers,
            params={
                "datetime_from": dt_from,
                "datetime_to": dt_to,
                "limit": 1000,
                "page": page,
            },
            rate_limiter=rate_limiter,
            timeout=timeout,
            sleep_fn=sleep_fn,
            session=session,
        )
        results = payload.get("results")
        if not isinstance(results, list):
            raise ValueError(f"OpenAQ /sensors/{station.sensor_id}/hours missing results list")
        if not results:
            break

        for item in results:
            period = item.get("period") or {}
            dt_raw = (period.get("datetimeFrom") or {}).get("utc")
            ts = pd.to_datetime(dt_raw, utc=True, errors="coerce")
            if pd.isna(ts):
                continue
            ts_hour = ts.floor("h")
            if ts_hour < window_start or ts_hour >= window_end:
                continue
            param = item.get("parameter") or {}
            units = param.get("units")
            if units is not None and units not in VALID_PM25_UNITS:
                raise ValueError(f"Unexpected PM2.5 unit {units!r} on station {station.station_id}")
            raw_val = pd.to_numeric(item.get("value"), errors="coerce")
            rows.append(
                {
                    "station_id": station.station_id,
                    "event_time": ts_hour,
                    "pm25_ug_m3": float(raw_val) if pd.notna(raw_val) else np.nan,
                }
            )

        if len(results) < 1000:
            break
        page += 1

    if not rows:
        return pd.DataFrame(columns=["station_id", "event_time", "pm25_ug_m3"])
    frame = pd.DataFrame(rows)
    return (
        frame.sort_values("event_time")
        .drop_duplicates(subset=["station_id", "event_time"], keep="last")
        .reset_index(drop=True)
    )


def fetch_station_live_weather(
    station: StationTarget,
    *,
    window_start: pd.Timestamp,
    window_end: pd.Timestamp,
    now_utc: pd.Timestamp,
    rate_limiter: SlidingWindowRateLimiter,
    timeout: int = 30,
    sleep_fn: Callable[[float], None] = time.sleep,
    session: Any = requests,
) -> pd.DataFrame:
    """Fetch real-time hourly weather from Open-Meteo Forecast API (no 5-day ERA5 archive delay)."""
    hours_back = int(np.ceil(max(1.0, (now_utc - window_start).total_seconds() / 3600.0)))
    past_hours = min(max(hours_back + 2, 24), 720)
    payload = _request_json_with_retry(
        OPENMETEO_FORECAST_URL,
        headers={"Accept": "application/json"},
        params={
            "latitude": station.latitude,
            "longitude": station.longitude,
            "hourly": OPENMETEO_HOURLY_VARS,
            "wind_speed_unit": "ms",
            "timezone": "UTC",
            "past_hours": past_hours,
            "forecast_hours": 1,
        },
        rate_limiter=rate_limiter,
        timeout=timeout,
        sleep_fn=sleep_fn,
        session=session,
    )
    hourly = payload.get("hourly")
    if not isinstance(hourly, dict) or "time" not in hourly:
        raise ValueError(f"Open-Meteo response missing hourly table for {station.station_id}")

    times = pd.to_datetime(hourly["time"], utc=True, errors="coerce")
    n = len(times)

    def _col(key: str) -> pd.Series:
        vals = hourly.get(key)
        if not isinstance(vals, list) or len(vals) != n:
            raise ValueError(f"Open-Meteo hourly.{key} length mismatch for {station.station_id}")
        return pd.to_numeric(pd.Series(vals, dtype="float64"), errors="coerce")

    frame = pd.DataFrame(
        {
            "station_id": station.station_id,
            "event_time": times.floor("h"),
            "temperature_c": _col("temperature_2m"),
            "relative_humidity_pct": _col("relative_humidity_2m"),
            "wind_speed_m_s": _col("wind_speed_10m"),
            "wind_direction_deg": _col("wind_direction_10m"),
            "precipitation_mm": _col("precipitation"),
        }
    )
    frame = frame.loc[
        frame["event_time"].notna()
        & (frame["event_time"] >= window_start)
        & (frame["event_time"] < window_end)
    ]
    return (
        frame.sort_values("event_time")
        .drop_duplicates(subset=["station_id", "event_time"], keep="last")
        .reset_index(drop=True)
    )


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
        empty = pd.DataFrame(columns=FEATURE_COLUMNS)
        empty["station_id"] = empty["station_id"].astype("string")
        empty["event_time"] = pd.to_datetime(empty["event_time"], utc=True)
        for col in FEATURE_COLUMNS[2:]:
            empty[col] = empty[col].astype(float)
        return empty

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
            part_frame = _merge_frames_prefer_newer(existing, part_frame)
        _atomic_write_parquet(part_frame, part_path)
        updated_paths.append(part_path)
    return updated_paths


def _upload_to_minio(
    updated_partitions: list[Path],
    runs_log_path: Path,
    *,
    minio_prefix: str,
) -> list[str]:
    client = create_client()
    ensure_buckets(client, ("raw",))
    prefix = minio_prefix.strip("/")
    uploaded: list[str] = []
    for part_path in updated_partitions:
        rel = f"{part_path.parent.name}/{part_path.name}"
        key = f"{prefix}/{rel}" if prefix else rel
        client.upload_file(str(part_path), "raw", key)
        uploaded.append(key)
    if runs_log_path.is_file():
        log_key = f"{prefix}/ingest_runs.jsonl" if prefix else "ingest_runs.jsonl"
        client.upload_file(str(runs_log_path), "raw", log_key)
        uploaded.append(log_key)
    return uploaded


def _upload_run_to_r2(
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

    suffix = 0
    while True:
        run_slug = base_id if suffix == 0 else f"{base_id}-{suffix}"
        obs_key = f"{prefix}/runs/run={run_slug}/observations.parquet"
        sum_key = f"{prefix}/runs/run={run_slug}/run_summary.json"
        if not object_exists(client, target_bucket, obs_key) and not object_exists(
            client, target_bucket, sum_key
        ):
            break
        suffix += 1

    with tempfile.TemporaryDirectory(prefix="vn-live-r2-") as tmp_dir:
        tmp_path = Path(tmp_dir)
        obs_file = tmp_path / "observations.parquet"
        sum_file = tmp_path / "run_summary.json"
        batch.to_parquet(obs_file, index=False, compression="snappy")
        uploaded_keys = [obs_key, sum_key]
        summary_with_keys = {**summary_dict, "r2_keys_uploaded": uploaded_keys}
        sum_file.write_text(json.dumps(summary_with_keys, indent=2), encoding="utf-8")

        client.upload_file(str(obs_file), target_bucket, obs_key)
        client.upload_file(str(sum_file), target_bucket, sum_key)
    return uploaded_keys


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

    rate_limiter = SlidingWindowRateLimiter(
        max_requests=max_requests_per_minute,
        period_seconds=60.0,
        sleep_fn=sleep_fn,
    )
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
        except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
            failed_calls.append(
                {
                    "source": "openaq",
                    "station_id": station.station_id,
                    "sensor_id": station.sensor_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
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
        except (requests.RequestException, ValueError, KeyError, TypeError, RuntimeError) as exc:
            failed_calls.append(
                {
                    "source": "openmeteo",
                    "station_id": station.station_id,
                    "error_type": type(exc).__name__,
                    "message": str(exc),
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
        "requests_made": rate_limiter.total_acquired,
        "duration_seconds": duration_sec,
        "partitions_updated": [str(p.relative_to(output_dir)) for p in updated_partitions],
        "r2_keys_uploaded": [],
    }

    if upload_r2:
        r2_keys = _upload_run_to_r2(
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
        _upload_to_minio(updated_partitions, runs_log_path, minio_prefix=minio_prefix)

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


def _load_local_observations_and_runs(
    output_dir: Path,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    output_dir = Path(output_dir)
    part_files = sorted(output_dir.glob("date=*/data.parquet"))
    if part_files:
        merged = pd.read_parquet(part_files[0])
        for part in part_files[1:]:
            merged = _merge_frames_prefer_newer(merged, pd.read_parquet(part))
        obs = normalize_feature_table(merged)
    else:
        obs = pd.DataFrame(columns=FEATURE_COLUMNS)

    runs: list[dict[str, Any]] = []
    runs_log = output_dir / "ingest_runs.jsonl"
    if runs_log.is_file():
        for line in runs_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                runs.append(json.loads(line))
    return obs, runs


def _load_r2_observations_and_runs(
    *,
    r2_prefix: str,
    s3_client: Any = None,
    bucket: str | None = None,
) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    client = s3_client or create_s3_client()
    target_bucket = bucket or os.environ["SHARED_S3_BUCKET"]
    runs_prefix = f"{r2_prefix.strip('/')}/runs/"

    keys: list[str] = []
    paginator = client.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=target_bucket, Prefix=runs_prefix):
        for obj in page.get("Contents", []):
            keys.append(str(obj["Key"]))
    keys.sort()

    obs = pd.DataFrame(columns=FEATURE_COLUMNS)
    runs: list[dict[str, Any]] = []
    for key in keys:
        body_bytes = client.get_object(Bucket=target_bucket, Key=key)["Body"].read()
        if key.endswith("/observations.parquet"):
            incoming = pd.read_parquet(io.BytesIO(body_bytes))
            if not incoming.empty:
                obs = (
                    normalize_feature_table(incoming)
                    if obs.empty
                    else _merge_frames_prefer_newer(obs, incoming)
                )
        elif key.endswith("/run_summary.json"):
            runs.append(json.loads(body_bytes.decode("utf-8")))
    return obs, runs


def generate_ingest_report(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    hours: int = DEFAULT_REPORT_HOURS,
    from_r2: bool = False,
    r2_prefix: str = DEFAULT_R2_PREFIX,
    r2_client: Any = None,
    r2_bucket: str | None = None,
) -> dict[str, Any]:
    """Compute rows/hour, missing % per station, and failed API calls over the last ``hours``."""
    if hours < 1:
        raise ValueError("hours must be >= 1")

    if from_r2:
        obs, runs = _load_r2_observations_and_runs(
            r2_prefix=r2_prefix, s3_client=r2_client, bucket=r2_bucket
        )
    else:
        obs, runs = _load_local_observations_and_runs(output_dir)

    if obs.empty:
        return {
            "hours_requested": hours,
            "hours_covered": 0,
            "span_hours": 0,
            "window_start_utc": None,
            "window_end_exclusive_utc": None,
            "total_runs": len(runs),
            "total_rows": 0,
            "avg_rows_per_hour": 0.0,
            "min_rows_per_hour": 0,
            "max_rows_per_hour": 0,
            "missing_per_station": {},
            "total_failed_calls": sum(int(r.get("failed_calls_count", 0)) for r in runs),
            "failed_calls_by_source": {},
        }

    max_ts = obs["event_time"].max()
    window_end = max_ts + pd.Timedelta(hours=1)
    earliest_allowed = window_end - pd.Timedelta(hours=hours)
    subset = obs.loc[obs["event_time"] >= earliest_allowed].copy()

    min_ts = subset["event_time"].min()
    span_hours = int((window_end - min_ts) / pd.Timedelta(hours=1))
    hourly_counts = subset.groupby("event_time")["station_id"].count()
    distinct_hours = int(hourly_counts.shape[0])

    missing_per_station: dict[str, dict[str, Any]] = {}
    for station_id in sorted(subset["station_id"].unique()):
        st_rows = subset.loc[subset["station_id"] == station_id]
        valid_pm25 = int(st_rows["pm25_ug_m3"].notna().sum())
        missing_pm25 = max(0, span_hours - valid_pm25)
        missing_pct = round((100.0 * missing_pm25 / span_hours), 2) if span_hours > 0 else 0.0
        missing_per_station[str(station_id)] = {
            "expected_hours": span_hours,
            "recorded_rows": int(len(st_rows)),
            "valid_pm25_hours": valid_pm25,
            "missing_pm25_hours": missing_pm25,
            "missing_pct": missing_pct,
        }

    relevant_runs: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for run in runs:
        rid = str(run.get("run_id", ""))
        if rid and rid in seen_run_ids:
            continue
        run_end = pd.to_datetime(run.get("window_end_utc"), utc=True, errors="coerce")
        run_start = pd.to_datetime(run.get("window_start_utc"), utc=True, errors="coerce")
        if pd.notna(run_end) and pd.notna(run_start):
            if run_end <= min_ts or run_start >= window_end:
                continue
        if rid:
            seen_run_ids.add(rid)
        relevant_runs.append(run)

    failed_by_source: dict[str, int] = {}
    total_failed = 0
    for run in relevant_runs:
        calls = run.get("failed_calls") or []
        total_failed += len(calls)
        for item in calls:
            src = str(item.get("source", "unknown"))
            failed_by_source[src] = failed_by_source.get(src, 0) + 1

    return {
        "hours_requested": hours,
        "hours_covered": distinct_hours,
        "span_hours": span_hours,
        "window_start_utc": _format_utc(min_ts),
        "window_end_exclusive_utc": _format_utc(window_end),
        "total_runs": len(relevant_runs),
        "total_rows": int(len(subset)),
        "avg_rows_per_hour": round(float(len(subset)) / float(span_hours), 2),
        "min_rows_per_hour": int(hourly_counts.min()) if distinct_hours == span_hours else 0,
        "max_rows_per_hour": int(hourly_counts.max()),
        "missing_per_station": missing_per_station,
        "total_failed_calls": total_failed,
        "failed_calls_by_source": failed_by_source,
    }


def format_report_markdown(report: dict[str, Any]) -> str:
    """Format the 48-hour operational metrics as a Markdown summary for ClickUp."""
    lines = [
        f"### Live Vietnam Hourly Ingestion Report ({report['span_hours']}h window)",
        f"- **UTC Window:** `{report['window_start_utc']}` -> `{report['window_end_exclusive_utc']}`",
        f"- **Distinct hours covered:** `{report['hours_covered']} / {report['span_hours']}` "
        f"across `{report['total_runs']}` hourly runs",
        f"- **Rows per hour:** avg `{report['avg_rows_per_hour']}` "
        f"(min `{report['min_rows_per_hour']}`, max `{report['max_rows_per_hour']}`, "
        f"total `{report['total_rows']}` rows)",
        f"- **Failed API calls:** `{report['total_failed_calls']}` "
        f"(`{report['failed_calls_by_source']}`)",
        "",
        "| Station ID | Expected Hours | Valid PM2.5 Hours | Missing PM2.5 Hours | Missing % |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sid, stats in report["missing_per_station"].items():
        lines.append(
            f"| `{sid}` | {stats['expected_hours']} | {stats['valid_pm25_hours']} | "
            f"{stats['missing_pm25_hours']} | {stats['missing_pct']:.2f}% |"
        )
    return "\n".join(lines)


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
        help="Aggregate stored observations and print the operational report.",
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
        help="Max HTTP requests per minute, capped at <= 60 (default: 50).",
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
    parser.add_argument(
        "--from-r2",
        action="store_true",
        help="Read run snapshots from Cloudflare R2 instead of local --output-dir for --report.",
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
            from_r2=args.from_r2,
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
    if not (1 <= args.max_requests_per_minute <= OPENAQ_QUOTA_PER_MINUTE):
        parser.error(f"--max-requests-per-minute must be between 1 and {OPENAQ_QUOTA_PER_MINUTE}")
    if args.daemon and args.interval_seconds < 60:
        parser.error("--interval-seconds must be >= 60 in --daemon mode")

    while True:
        cycle_started = time.monotonic()
        try:
            run_live_ingest_cycle(
                api_key=api_key,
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
        except Exception:
            if not args.daemon:
                raise
            logger.exception("Unhandled error in daemon ingestion cycle; retrying next interval")

        if not args.daemon:
            return 0
        elapsed = time.monotonic() - cycle_started
        sleep_sec = max(1.0, float(args.interval_seconds) - elapsed)
        logger.info("Daemon sleeping %.1fs until next hourly pull", sleep_sec)
        time.sleep(sleep_sec)


if __name__ == "__main__":
    raise SystemExit(main())
