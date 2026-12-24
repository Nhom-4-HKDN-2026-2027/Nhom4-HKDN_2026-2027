"""Unit tests for hourly live Vietnam ingestion, rate limiting, R2 upload, and 48h reports."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import requests
from botocore.exceptions import ClientError

from ingest.feature_contract import FEATURE_COLUMNS
from ingest.live_vietnam_ingest import (
    OPENAQ_BASE_URL,
    OPENMETEO_FORECAST_URL,
    SlidingWindowRateLimiter,
    StationTarget,
    _request_json_with_retry,
    fetch_station_live_weather,
    format_report_markdown,
    generate_ingest_report,
    run_live_ingest_cycle,
)


class _FakeResponse:
    def __init__(
        self,
        status_code: int,
        payload: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status_code = status_code
        self._payload = payload if payload is not None else {}
        self.headers = headers or {}

    def json(self) -> dict[str, Any]:
        return self._payload

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[tuple[str, str], bytes] = {}
        self.uploads: list[tuple[str, str]] = []

    def head_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        if (Bucket, Key) not in self.objects:
            raise ClientError(
                {"Error": {"Code": "404"}, "ResponseMetadata": {"HTTPStatusCode": 404}},
                "HeadObject",
            )
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    def upload_file(self, Filename: str, Bucket: str, Key: str) -> None:
        self.objects[(Bucket, Key)] = Path(Filename).read_bytes()
        self.uploads.append((Bucket, Key))

    def get_object(self, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

    def get_paginator(self, operation_name: str):
        assert operation_name == "list_objects_v2"
        objects = self.objects

        class _Paginator:
            def paginate(self, Bucket: str, Prefix: str):
                contents = [
                    {"Key": k, "Size": len(v)}
                    for (b, k), v in sorted(objects.items())
                    if b == Bucket and k.startswith(Prefix)
                ]
                yield {"Contents": contents}

        return _Paginator()


def _locations_payload() -> dict[str, Any]:
    return {
        "results": [
            {
                "id": 1001,
                "name": "Hanoi Test Station",
                "locality": "Hanoi",
                "coordinates": {"latitude": 21.0285, "longitude": 105.8542},
                "datetimeLast": {"utc": "2026-12-24T09:00:00Z"},
                "sensors": [
                    {
                        "id": 9001,
                        "parameter": {"id": 2, "name": "pm25"},
                        "datetimeLast": {"utc": "2026-12-24T09:00:00Z"},
                        "coverage": {"observedCount": 100},
                    }
                ],
            },
            {
                "id": 2002,
                "name": "HCMC Test Station",
                "locality": "Ho Chi Minh City",
                "coordinates": {"latitude": 10.7769, "longitude": 106.7009},
                "datetimeLast": {"utc": "2026-12-24T09:00:00Z"},
                "sensors": [
                    {
                        "id": 9002,
                        "parameter": {"id": 2, "name": "pm25"},
                        "datetimeLast": {"utc": "2026-12-24T09:00:00Z"},
                        "coverage": {"observedCount": 100},
                    }
                ],
            },
        ]
    }


def _openmeteo_payload(times: list[str], *, temp: float = 26.5, rh: float = 70.0) -> dict[str, Any]:
    n = len(times)
    return {
        "hourly": {
            "time": times,
            "temperature_2m": [temp] * n,
            "relative_humidity_2m": [rh] * n,
            "wind_speed_10m": [2.4] * n,
            "wind_direction_10m": [135.0] * n,
            "precipitation": [0.1] * n,
        }
    }


def test_rate_limiter_enforces_sliding_window_and_quota_cap():
    with pytest.raises(ValueError, match="between 1 and 60"):
        SlidingWindowRateLimiter(max_requests=61)

    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep_fn(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    limiter = SlidingWindowRateLimiter(
        max_requests=2, period_seconds=60.0, clock=clock, sleep_fn=sleep_fn
    )
    limiter.acquire()
    now[0] = 10.0
    limiter.acquire()
    now[0] = 15.0
    limiter.acquire()  # must wait 45s until t=60.0

    assert limiter.total_acquired == 3
    assert sleeps == [pytest.approx(45.0)]


def test_request_json_with_retry_handles_429_and_503_backoff():
    calls = 0
    sleeps: list[float] = []

    class _Session:
        def get(self, url, headers, params, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                return _FakeResponse(429, headers={"x-ratelimit-reset": "7"})
            if calls == 2:
                return _FakeResponse(503)
            return _FakeResponse(200, {"ok": True})

    limiter = SlidingWindowRateLimiter(max_requests=50, sleep_fn=sleeps.append)
    payload = _request_json_with_retry(
        f"{OPENAQ_BASE_URL}/locations",
        headers={"X-API-Key": "test-key"},
        params={},
        rate_limiter=limiter,
        sleep_fn=sleeps.append,
        session=_Session(),
    )
    assert payload == {"ok": True}
    assert calls == 3
    assert sleeps == [7.0, 4.0]  # retry-after/reset=7s, then 2**attempt=4s on attempt 2


def test_fetch_station_live_weather_uses_forecast_endpoint_and_filters_window():
    seen: list[tuple[str, dict[str, Any]]] = []
    times = [
        "2026-12-24T05:00",
        "2026-12-24T06:00",
        "2026-12-24T07:00",
        "2026-12-24T08:00",
    ]

    class _Session:
        def get(self, url, headers, params, timeout):
            seen.append((url, params))
            return _FakeResponse(200, _openmeteo_payload(times))

    station = StationTarget(
        city="Hanoi",
        station_id="1001",
        station_name="Hanoi Test",
        sensor_id=9001,
        latitude=21.0285,
        longitude=105.8542,
    )
    df = fetch_station_live_weather(
        station,
        window_start=pd.Timestamp("2026-12-24T06:00:00Z"),
        window_end=pd.Timestamp("2026-12-24T08:00:00Z"),
        now_utc=pd.Timestamp("2026-12-24T08:10:00Z"),
        rate_limiter=SlidingWindowRateLimiter(max_requests=50),
        session=_Session(),
    )
    assert seen[0][0] == OPENMETEO_FORECAST_URL
    assert seen[0][1]["wind_speed_unit"] == "ms"
    assert seen[0][1]["timezone"] == "UTC"
    assert len(df) == 2
    assert list(df["event_time"]) == [
        pd.Timestamp("2026-12-24T06:00:00Z"),
        pd.Timestamp("2026-12-24T07:00:00Z"),
    ]


def test_run_live_ingest_cycle_handles_failures_sanitizes_and_merges_idempotently(tmp_path):
    now1 = pd.Timestamp("2026-12-24T10:10:00Z")
    now2 = pd.Timestamp("2026-12-24T11:10:00Z")
    fake_s3 = _FakeS3Client()
    phase = {"step": 1}

    class _Session:
        def get(self, url, headers, params, timeout):
            if url == f"{OPENAQ_BASE_URL}/locations":
                return _FakeResponse(200, _locations_payload())
            if url == f"{OPENAQ_BASE_URL}/sensors/9001/hours":
                # Run 1 returns 06:00 valid, 07:00 negative (sanitized -> NaN), 08:00 & 09:00 missing.
                # Run 2 fills in 08:00 and 10:00 idempotently!
                if phase["step"] == 1:
                    return _FakeResponse(
                        200,
                        {
                            "results": [
                                {
                                    "period": {"datetimeFrom": {"utc": "2026-12-24T06:00:00Z"}},
                                    "parameter": {"id": 2, "units": "µg/m³"},
                                    "value": 42.0,
                                },
                                {
                                    "period": {"datetimeFrom": {"utc": "2026-12-24T07:00:00Z"}},
                                    "parameter": {"id": 2, "units": "µg/m³"},
                                    "value": -5.0,
                                },
                            ]
                        },
                    )
                return _FakeResponse(
                    200,
                    {
                        "results": [
                            {
                                "period": {"datetimeFrom": {"utc": "2026-12-24T08:00:00Z"}},
                                "parameter": {"id": 2, "units": "µg/m³"},
                                "value": 55.0,
                            },
                            {
                                "period": {"datetimeFrom": {"utc": "2026-12-24T10:00:00Z"}},
                                "parameter": {"id": 2, "units": "µg/m³"},
                                "value": 61.0,
                            },
                        ]
                    },
                )
            if url == f"{OPENAQ_BASE_URL}/sensors/9002/hours":
                # Simulate persistent outage on station 2002 in Run 1; must NOT fail the job.
                if phase["step"] == 1:
                    return _FakeResponse(503)
                return _FakeResponse(
                    200,
                    {
                        "results": [
                            {
                                "period": {"datetimeFrom": {"utc": "2026-12-24T10:00:00Z"}},
                                "parameter": {"id": 2, "units": "µg/m³"},
                                "value": 33.0,
                            }
                        ]
                    },
                )
            if url == OPENMETEO_FORECAST_URL:
                rh = 120.0 if phase["step"] == 1 else 68.0  # 120% sanitized -> NaN in Run 1
                times = [
                    "2026-12-24T06:00",
                    "2026-12-24T07:00",
                    "2026-12-24T08:00",
                    "2026-12-24T09:00",
                    "2026-12-24T10:00",
                ]
                return _FakeResponse(200, _openmeteo_payload(times, rh=rh))
            raise AssertionError(f"Unexpected URL: {url}")

    summary1 = run_live_ingest_cycle(
        api_key="dummy-key",
        output_dir=tmp_path,
        lookback_hours=4,
        now_utc=now1,
        upload_r2=True,
        r2_client=fake_s3,
        r2_bucket="nhom4-data",
        sleep_fn=lambda _: None,
        session=_Session(),
    )
    assert summary1.stations_count == 2
    assert summary1.rows_written == 8  # 2 stations x 4 hours
    assert summary1.failed_calls_count == 1
    assert summary1.failed_calls[0]["source"] == "openaq"
    assert summary1.failed_calls[0]["station_id"] == "2002"
    assert len(summary1.r2_keys_uploaded) == 2
    assert "raw/vietnam_live/runs/run=20261224T101000Z/observations.parquet" in (
        summary1.r2_keys_uploaded
    )

    part_path = tmp_path / "date=2026-12-24" / "data.parquet"
    df1 = pd.read_parquet(part_path)
    assert list(df1.columns) == FEATURE_COLUMNS
    # Negative PM2.5 (-5.0) and out-of-range humidity (120%) must be sanitized to NaN
    st1_07 = df1.loc[
        (df1["station_id"] == "1001") & (df1["event_time"] == pd.Timestamp("2026-12-24T07:00:00Z"))
    ].iloc[0]
    assert np.isnan(st1_07["pm25_ug_m3"])
    assert np.isnan(st1_07["relative_humidity_pct"])

    # Run 2 with overlapping lookback window + same timestamp collision check for R2 immutability
    phase["step"] = 2
    summary2 = run_live_ingest_cycle(
        api_key="dummy-key",
        output_dir=tmp_path,
        lookback_hours=4,
        now_utc=now2,
        upload_r2=True,
        r2_client=fake_s3,
        r2_bucket="nhom4-data",
        sleep_fn=lambda _: None,
        session=_Session(),
    )
    # Station catalog must be reused from 24h cache (no extra /locations call)
    assert summary2.failed_calls_count == 0

    df2 = pd.read_parquet(part_path)
    # Total unique station-hours across [06:00, 11:00) = 5 hours x 2 stations = 10 rows (no duplicates!)
    assert len(df2) == 10
    st1_06 = df2.loc[
        (df2["station_id"] == "1001") & (df2["event_time"] == pd.Timestamp("2026-12-24T06:00:00Z"))
    ].iloc[0]
    st1_08 = df2.loc[
        (df2["station_id"] == "1001") & (df2["event_time"] == pd.Timestamp("2026-12-24T08:00:00Z"))
    ].iloc[0]
    assert st1_06["pm25_ug_m3"] == pytest.approx(42.0)  # preserved from Run 1
    assert st1_08["pm25_ug_m3"] == pytest.approx(55.0)  # backfilled by Run 2

    # Same run_id collision on R2 must write a new suffix instead of overwriting
    run_live_ingest_cycle(
        api_key="dummy-key",
        output_dir=tmp_path,
        lookback_hours=4,
        now_utc=now2,
        upload_r2=True,
        r2_client=fake_s3,
        r2_bucket="nhom4-data",
        sleep_fn=lambda _: None,
        session=_Session(),
    )
    assert any("run=20261224T111000Z-1/" in key for _, key in fake_s3.uploads)

    # Verify both local and R2 48h reports match
    local_report = generate_ingest_report(output_dir=tmp_path, hours=48)
    r2_report = generate_ingest_report(
        hours=48, from_r2=True, r2_client=fake_s3, r2_bucket="nhom4-data"
    )
    for report in (local_report, r2_report):
        assert report["span_hours"] == 5
        assert report["hours_covered"] == 5
        assert report["total_rows"] == 10
        assert report["avg_rows_per_hour"] == 2.0
        assert report["total_failed_calls"] == 1
        assert report["failed_calls_by_source"] == {"openaq": 1}
        assert report["missing_per_station"]["1001"]["valid_pm25_hours"] == 3
        assert report["missing_per_station"]["1001"]["missing_pct"] == pytest.approx(40.0)
        assert report["missing_per_station"]["2002"]["valid_pm25_hours"] == 1
        assert report["missing_per_station"]["2002"]["missing_pct"] == pytest.approx(80.0)

    md = format_report_markdown(local_report)
    assert "| `1001` | 5 | 3 | 2 | 40.00% |" in md
    assert "Failed API calls:** `1`" in md

    # Verify JSONL audit log contains valid JSON lines
    lines = (tmp_path / "ingest_runs.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    assert json.loads(lines[0])["run_id"] == "20261224T101000Z"

