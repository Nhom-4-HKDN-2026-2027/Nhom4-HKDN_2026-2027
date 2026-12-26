"""HTTP client, sliding-window rate limiter, and live fetchers for Vietnam air quality.

Calls OpenAQ API v3 (hourly PM2.5) and Open-Meteo Forecast API (real-time hourly
weather without the 5-day ERA5 archive lag) while keeping outbound traffic strictly
under OpenAQ's 60 requests/minute quota.
"""

from __future__ import annotations

import json
import logging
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

from ingest.fetch_openaq import (
    OPENAQ_BASE_URL,
    PM25_PARAMETER_ID,
    VIETNAM_COUNTRY_ISO,
    _infer_city,
    _parse_city_bboxes,
    default_city_bboxes,
)

logger = logging.getLogger(__name__)

OPENMETEO_FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
OPENMETEO_HOURLY_VARS = (
    "temperature_2m,relative_humidity_2m,wind_speed_10m,wind_direction_10m,precipitation"
)
OPENAQ_QUOTA_PER_MINUTE = 60
DEFAULT_MAX_REQUESTS_PER_MINUTE = 50
DEFAULT_CATALOG_TTL_HOURS = 24.0
DEFAULT_RECENCY_DAYS = 30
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


class SlidingWindowRateLimiter:
    """Pace outbound HTTP requests to at most ``max_requests`` per ``period_seconds``."""

    def __init__(
        self,
        max_requests: int = DEFAULT_MAX_REQUESTS_PER_MINUTE,
        period_seconds: float = 60.0,
        *,
        clock: Callable[[], float] = time.monotonic,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        if not (1 <= int(max_requests) < OPENAQ_QUOTA_PER_MINUTE):
            raise ValueError(
                f"max_requests must be between 1 and {OPENAQ_QUOTA_PER_MINUTE - 1}, got {max_requests}"
            )
        if not np.isfinite(period_seconds) or period_seconds <= 0:
            raise ValueError(f"period_seconds must be > 0, got {period_seconds}")
        self.max_requests = int(max_requests)
        self.period_seconds = float(period_seconds)
        self._clock = clock
        self._sleep = sleep_fn
        self._timestamps: deque[float] = deque()
        self.total_acquired = 0
        self.deadline: float | None = None

    def check_budget(self, delay: float = 0) -> None:
        """Reserve time for persistence when a cycle has a request deadline."""
        if self.deadline is not None and self._clock() + delay >= self.deadline:
            raise requests.Timeout("HTTP cycle budget exhausted")

    def acquire(self) -> None:
        """Block if needed until a request slot is available in the sliding window."""
        while True:
            self.check_budget()
            now = self._clock()
            while self._timestamps and self._timestamps[0] + self.period_seconds <= now:
                self._timestamps.popleft()
            if len(self._timestamps) < self.max_requests:
                break
            wait = self._timestamps[0] + self.period_seconds - now
            self.check_budget(wait)
            self._sleep(wait)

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


def _parse_retry_wait_seconds(resp: requests.Response, url: str) -> float:
    raw_reset = resp.headers.get("Retry-After")
    if raw_reset is None and url.startswith(OPENAQ_BASE_URL + "/"):
        raw_reset = resp.headers.get("x-ratelimit-reset")
    if raw_reset is None:
        return 60.0
    try:
        seconds = float(raw_reset)
        return max(1.0, seconds) if np.isfinite(seconds) else 60.0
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
            rate_limiter.check_budget(backoff)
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
            rate_limiter.check_budget(wait_sec)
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
            rate_limiter.check_budget(backoff)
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
        if not isinstance(payload, dict):
            return None
        fetched_at = pd.to_datetime(payload.get("fetched_at_utc"), utc=True, errors="raise")
        if not isinstance(fetched_at, pd.Timestamp) or fetched_at > now_utc:
            return None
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
    except (
        requests.RequestException,
        ValueError,
        KeyError,
        TypeError,
        RuntimeError,
        AttributeError,
        OverflowError,
    ) as exc:
        if failed_calls is not None:
            failed_calls.append(
                {
                    "source": "openaq_locations",
                    "station_id": None,
                    "error_type": type(exc).__name__,
                    "message": "Station discovery failed",
                }
            )
        logger.warning(
            "OpenAQ station discovery failed (%s); checking stale cache", type(exc).__name__
        )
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
            if not isinstance(item, dict):
                raise ValueError("Invalid OpenAQ hourly record")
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
    return frame.groupby(["station_id", "event_time"], as_index=False).last()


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
    return frame.groupby(["station_id", "event_time"], as_index=False).last()
