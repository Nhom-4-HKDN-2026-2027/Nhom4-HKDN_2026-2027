"""Unit tests for hourly live Vietnam ingestion, rate limiting, R2 deduplication, and 48h reports."""

from __future__ import annotations

import io
import json
from typing import Any
from unittest.mock import Mock, patch

import numpy as np
import pandas as pd
import pytest
import requests
from botocore.exceptions import ClientError

from ingest.feature_contract import FEATURE_COLUMNS
from ingest.fetch_openaq import OPENAQ_BASE_URL
from ingest.live_vietnam_client import (
    OPENMETEO_FORECAST_URL,
    SlidingWindowRateLimiter,
    StationTarget,
    _request_json_with_retry,
    discover_vietnam_stations,
    fetch_station_live_pm25,
    fetch_station_live_weather,
)
from ingest.live_vietnam_ingest import main, run_live_ingest_cycle
from ingest.live_vietnam_report import format_report_markdown, generate_ingest_report
from ingest.live_vietnam_storage import (
    _r2_run_sort_key,
    build_live_hourly_batch,
    deduplicate_observations,
    load_r2_observations_and_runs,
    upload_run_to_r2,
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

    def put_object(self, *, Bucket, Key, Body, IfNoneMatch):
        assert IfNoneMatch == "*"
        if (Bucket, Key) in self.objects:
            raise ClientError(
                {
                    "Error": {"Code": "PreconditionFailed"},
                    "ResponseMetadata": {"HTTPStatusCode": 412},
                },
                "PutObject",
            )
        self.objects[Bucket, Key] = Body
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
                if not contents:
                    yield {}
                for i in range(0, len(contents), 1000):
                    yield {"Contents": contents[i : i + 1000]}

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
    with pytest.raises(ValueError, match="between 1 and 59"):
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
    assert sleeps == [7.0, 4.0]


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


def test_deduplicate_observations_across_overlapping_runs_and_numeric_r2_sort():
    def _frame(rows: list[tuple[str, str, float | None]]) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {
                    "station_id": sid,
                    "event_time": pd.Timestamp(ts),
                    "pm25_ug_m3": np.nan if pm is None else pm,
                    "temperature_c": 25.0,
                    "relative_humidity_pct": 70.0,
                    "wind_speed_m_s": 2.0,
                    "wind_direction_deg": 180.0,
                    "precipitation_mm": 0.0,
                }
                for sid, ts, pm in rows
            ]
        )

    run1 = _frame([("1001", "2026-12-24T06:00:00Z", 40.0), ("1001", "2026-12-24T07:00:00Z", None)])
    run2 = _frame([("1001", "2026-12-24T06:00:00Z", None), ("1001", "2026-12-24T07:00:00Z", 52.5)])
    run3 = _frame([("1001", "2026-12-24T07:00:00Z", 53.0), ("1001", "2026-12-24T08:00:00Z", 60.0)])

    dedup = deduplicate_observations([run1, run2, run3])
    assert len(dedup) == 3
    assert not dedup.duplicated(["station_id", "event_time"]).any()
    # 06:00Z preserved 40.0 despite transient NaN in run2; 07:00Z updated to latest 53.0 in run3
    assert list(dedup["pm25_ug_m3"]) == [
        pytest.approx(40.0),
        pytest.approx(53.0),
        pytest.approx(60.0),
    ]

    keys = [
        "raw/vietnam_live/runs/run=20261224T111000Z-10/observations.parquet",
        "raw/vietnam_live/runs/run=20261224T111000Z-2/observations.parquet",
        "raw/vietnam_live/runs/run=20261224T111000Z/observations.parquet",
    ]
    assert sorted(keys, key=_r2_run_sort_key) == [
        "raw/vietnam_live/runs/run=20261224T111000Z/observations.parquet",
        "raw/vietnam_live/runs/run=20261224T111000Z-2/observations.parquet",
        "raw/vietnam_live/runs/run=20261224T111000Z-10/observations.parquet",
    ]


def test_run_live_ingest_cycle_and_r2_default_report_on_ephemeral_runner(tmp_path, capsys):
    now1 = pd.Timestamp("2026-12-24T10:10:00Z")
    now2 = pd.Timestamp("2026-12-24T11:10:00Z")
    fake_s3 = _FakeS3Client()
    phase = {"step": 1}

    class _Session:
        def get(self, url, headers, params, timeout):
            if url == f"{OPENAQ_BASE_URL}/locations":
                return _FakeResponse(200, _locations_payload())
            if url == f"{OPENAQ_BASE_URL}/sensors/9001/hours":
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
                rh = 120.0 if phase["step"] == 1 else 68.0
                times = [
                    "2026-12-24T06:00",
                    "2026-12-24T07:00",
                    "2026-12-24T08:00",
                    "2026-12-24T09:00",
                    "2026-12-24T10:00",
                ]
                return _FakeResponse(200, _openmeteo_payload(times, rh=rh))
            raise AssertionError(f"Unexpected URL: {url}")

    # Simulate ephemeral GitHub Actions runners: each run uses a fresh empty local directory!
    runner1_dir = tmp_path / "runner_1"
    runner2_dir = tmp_path / "runner_2"
    runner3_dir = tmp_path / "runner_3"

    summary1 = run_live_ingest_cycle(
        api_key="dummy-key",
        output_dir=runner1_dir,
        lookback_hours=4,
        now_utc=now1,
        upload_r2=True,
        r2_client=fake_s3,
        r2_bucket="nhom4-data",
        sleep_fn=lambda _: None,
        session=_Session(),
    )
    assert summary1.stations_count == 2
    assert summary1.rows_written == 8
    assert summary1.failed_calls_count == 1
    assert summary1.failed_calls[0]["source"] == "openaq"
    assert summary1.failed_calls[0]["station_id"] == "2002"

    part_path = runner1_dir / "date=2026-12-24" / "data.parquet"
    df1 = pd.read_parquet(part_path)
    assert list(df1.columns) == FEATURE_COLUMNS
    st1_07 = df1.loc[
        (df1["station_id"] == "1001") & (df1["event_time"] == pd.Timestamp("2026-12-24T07:00:00Z"))
    ].iloc[0]
    assert np.isnan(st1_07["pm25_ug_m3"])
    assert np.isnan(st1_07["relative_humidity_pct"])

    phase["step"] = 2
    summary2 = run_live_ingest_cycle(
        api_key="dummy-key",
        output_dir=runner2_dir,
        lookback_hours=4,
        now_utc=now2,
        upload_r2=True,
        r2_client=fake_s3,
        r2_bucket="nhom4-data",
        sleep_fn=lambda _: None,
        session=_Session(),
    )
    assert summary2.failed_calls_count == 0

    # Third overlapping run at same timestamp writes suffix -1 without overwriting on R2
    run_live_ingest_cycle(
        api_key="dummy-key",
        output_dir=runner3_dir,
        lookback_hours=4,
        now_utc=now2,
        upload_r2=True,
        r2_client=fake_s3,
        r2_bucket="nhom4-data",
        sleep_fn=lambda _: None,
        session=_Session(),
    )
    assert any("run=20261224T111000Z-1/" in key for _, key in fake_s3.uploads)

    # Default generate_ingest_report() reads from R2 (from_r2=True by default) and deduplicates
    # 3 snapshots x 8 rows = 24 raw rows down to 10 unique (station_id, event_time) rows!
    r2_default_report = generate_ingest_report(hours=48, r2_client=fake_s3, r2_bucket="nhom4-data")
    assert r2_default_report["source"] == "r2"
    assert r2_default_report["raw_snapshot_rows"] == 24
    assert r2_default_report["deduplicated_total_rows"] == 10
    assert r2_default_report["total_rows"] == 10
    assert r2_default_report["span_hours"] == 5
    assert r2_default_report["hours_covered"] == 5
    assert r2_default_report["avg_rows_per_hour"] == 2.0
    assert r2_default_report["total_failed_calls"] == 1
    assert r2_default_report["failed_calls_by_source"] == {"openaq": 1}
    assert r2_default_report["missing_per_station"]["1001"]["valid_pm25_hours"] == 3
    assert r2_default_report["missing_per_station"]["1001"]["missing_pct"] == pytest.approx(40.0)
    assert r2_default_report["missing_per_station"]["2002"]["valid_pm25_hours"] == 1
    assert r2_default_report["missing_per_station"]["2002"]["missing_pct"] == pytest.approx(80.0)

    # CLI `--report` (without --from-r2!) must read from R2 by default even when --output-dir is empty
    empty_local = tmp_path / "wiped_runner"
    with (
        patch("ingest.live_vietnam_storage.create_s3_client", return_value=fake_s3),
        patch.dict("os.environ", {"SHARED_S3_BUCKET": "nhom4-data"}),
    ):
        rc = main(["--report", "--hours", "48", "--output-dir", str(empty_local), "--json"])
    assert rc == 0
    cli_report = json.loads(capsys.readouterr().out)
    assert cli_report["source"] == "r2"
    assert cli_report["raw_snapshot_rows"] == 24
    assert cli_report["total_rows"] == 10

    # CLI `--report --from-local` reads local partitions when explicitly requested
    rc_local = main(
        ["--report", "--hours", "48", "--from-local", "--output-dir", str(runner1_dir), "--json"]
    )
    assert rc_local == 0
    local_cli_report = json.loads(capsys.readouterr().out)
    assert local_cli_report["source"] == "local"
    assert local_cli_report["total_rows"] == 8

    md = format_report_markdown(r2_default_report)
    assert "source: Cloudflare R2" in md
    assert "deduplicated `24` raw rows -> `10` unique `(station_id, event_time)` rows" in md
    assert "| `1001` | 5 | 3 | 2 | 40.00% |" in md


@pytest.mark.parametrize("limit", [-1, 0, 60, 61])
def test_strict_quota(limit):
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(limit)


@pytest.mark.parametrize("period", [0, -1, np.nan, np.inf])
def test_invalid_period(period):
    with pytest.raises(ValueError):
        SlidingWindowRateLimiter(period_seconds=period)


@pytest.mark.parametrize("limit", [1, 50, 59])
def test_every_sliding_window_even_after_early_wakeup(limit):
    now = 0.0
    timestamps = []

    def sleep(seconds):
        nonlocal now
        now += seconds - 1 if seconds > 1 else seconds

    limiter = SlidingWindowRateLimiter(limit, clock=lambda: now, sleep_fn=sleep)
    for _ in range(3 * limit + 1):
        limiter.acquire()
        timestamps.append(now)
        assert sum(t > now - 60 for t in timestamps) <= limit
    assert now == 180


def _http(session, waits):
    return _request_json_with_retry(
        OPENAQ_BASE_URL + "/locations",
        headers={},
        params={},
        rate_limiter=SlidingWindowRateLimiter(),
        session=session,
        sleep_fn=waits.append,
        max_retries=3,
    )


@pytest.mark.parametrize(
    "header,expected",
    [
        ("7", 7),
        ("Thu, 01 Jan 1970 00:00:12 GMT", 12),
        ("0", 1),
        ("-2", 1),
        ("bad", 60),
        ("inf", 60),
        ("NaN", 60),
        (None, 60),
    ],
)
def test_retry_after(header, expected):
    session = Mock()
    session.get.side_effect = [
        _FakeResponse(429, headers={"Retry-After": header}),
        _FakeResponse(200),
    ]
    waits = []
    with patch("ingest.live_vietnam_client.time.time", return_value=0):
        assert _http(session, waits) == {}
    assert waits == [expected]


@pytest.mark.parametrize(
    "error", [500, 502, 503, 504, 429, requests.Timeout, requests.ConnectionError, 401, 403, 404]
)
def test_retry_exhaustion(error):
    session = Mock()
    if isinstance(error, int):
        session.get.return_value = _FakeResponse(error)
    else:
        session.get.side_effect = error
    waits = []
    with pytest.raises(requests.RequestException):
        _http(session, waits)
    assert waits == ([] if error in (401, 403, 404) else [60, 60] if error == 429 else [2, 4])
    assert session.get.call_count == len(waits) + 1


@pytest.mark.parametrize("body", [b"[]", b"{"])
def test_invalid_json(body):
    response = requests.Response()
    response.status_code = 200
    response._content = body
    session = Mock()
    session.get.return_value = response
    with pytest.raises(ValueError):
        _http(session, [])
    session.get.assert_called_once()


NOW = pd.Timestamp("2026-12-25T02:10Z")
END = NOW.floor("h")
START = END - pd.Timedelta(hours=4)
STATION = StationTarget("Hanoi", "1001", "A", 9001, 21.03, 105.85)


def test_catalog_pagination_cache_and_outage(tmp_path, caplog):
    a, b = _locations_payload()["results"]
    sensor = a["sensors"][0]
    a["sensors"] += [
        dict(sensor, id=33, coverage={"observedCount": 101}),
        dict(
            sensor,
            id=44,
            datetimeLast={"utc": "2026-12-23T09:00Z"},
            coverage={"observedCount": 200},
        ),
    ]
    invalid = [
        dict(a, id=i, coordinates={"latitude": lat, "longitude": 105})
        for i, lat in enumerate([None, np.nan, np.inf])
    ]
    invalid += [
        dict(a, id=4, locality="Hue", coordinates={"latitude": 16.4, "longitude": 107.6}),
        dict(a, id=5, sensors=[]),
    ]
    session = Mock()
    session.get.side_effect = [
        _FakeResponse(200, {"results": invalid + [a] * 995}),
        _FakeResponse(200, {"results": [b]}),
    ]
    failures = []

    def discover(hours=0, refresh=False):
        return discover_vietnam_stations(
            "dummy",
            rate_limiter=SlidingWindowRateLimiter(),
            output_dir=tmp_path,
            now_utc=NOW + pd.Timedelta(hours=hours),
            refresh_catalog=refresh,
            failed_calls=failures,
            sleep_fn=lambda _: None,
            session=session,
        )

    stations = discover()
    assert {s.sensor_id for s in stations} == {33, 9002}
    assert [c.kwargs["params"]["page"] for c in session.get.call_args_list] == [1, 2]
    assert discover(23) == stations and session.get.call_count == 2
    session.get.side_effect = None
    session.get.return_value = _FakeResponse(200, _locations_payload())
    assert len(discover(refresh=True)) == 2 and session.get.call_count == 3
    path = tmp_path / "stations_catalog.json"
    for i, content in enumerate(["{", "[]"], 4):
        path.write_text(content)
        assert len(discover()) == 2 and session.get.call_count == i
    session.get.side_effect = requests.Timeout("private-marker")
    assert len(discover(25)) == 2 and session.get.call_count == 9
    assert [f["source"] for f in failures] == ["openaq_locations"]
    assert "private-marker" not in caplog.text + json.dumps(failures)


def _reading(ts, value, units="ug/m3"):
    return {
        "period": {"datetimeFrom": {"utc": ts.isoformat()}},
        "parameter": {"units": units},
        "value": value,
    }


@pytest.mark.parametrize("unit", ["µg/m³", "μg/m³", "ug/m3", "mg/m3"])
def test_pm_window_units_and_duplicates(unit):
    session = Mock()
    session.get.side_effect = [
        _FakeResponse(
            200,
            {
                "results": [_reading(START - pd.Timedelta(hours=1), 1)] * 999
                + [_reading(START, 42, unit)]
            },
        ),
        _FakeResponse(
            200, {"results": [_reading(START, 45), _reading(START, None), _reading(END, 90)]}
        ),
    ]

    def fetch():
        return fetch_station_live_pm25(
            STATION,
            "dummy",
            window_start=START,
            window_end=END,
            rate_limiter=SlidingWindowRateLimiter(),
            session=session,
        )

    if unit == "mg/m3":
        with pytest.raises(ValueError, match="unit"):
            fetch()
    else:
        frame = fetch()
        assert list(frame.event_time) == [START] and list(frame.pm25_ug_m3) == [45]
        assert [c.kwargs["params"]["page"] for c in session.get.call_args_list] == [1, 2]


@pytest.mark.parametrize("missing", [True, False])
def test_weather_shape(missing):
    data = _openmeteo_payload(["2026-12-25T00:00"])
    if missing:
        del data["hourly"]["precipitation"]
    else:
        data["hourly"]["precipitation"] = []
    session = Mock()
    session.get.return_value = _FakeResponse(200, data)
    with pytest.raises(ValueError, match="precipitation"):
        fetch_station_live_weather(
            STATION,
            window_start=START,
            window_end=END,
            now_utc=NOW,
            rate_limiter=SlidingWindowRateLimiter(),
            session=session,
        )


def test_batch_contract_and_bounds():
    values = [
        [0, -90, 0, 0, 0, 0],
        [650, 70, 100, 1, 360, 2],
        [-1, -91, -1, -1, -1, -1],
        [-1, 71, 101, -1, 361, -1],
        [np.inf] * 6,
        [-np.inf] * 6,
    ]
    frame = pd.DataFrame(values, columns=FEATURE_COLUMNS[2:])
    frame["station_id"] = "1001"
    frame["event_time"] = pd.date_range(START, periods=6, freq="h")
    batch = build_live_hourly_batch(
        [STATION],
        [frame[FEATURE_COLUMNS[:3]]],
        [frame.drop(columns="pm25_ug_m3")],
        window_start=START,
        window_end=START + pd.Timedelta(hours=6),
    )
    assert list(batch) == FEATURE_COLUMNS and str(batch.station_id.dtype) == "string"
    assert str(batch.event_time.dt.tz) == "UTC" and batch.event_time.equals(frame.event_time)
    assert not batch.duplicated(FEATURE_COLUMNS[:2]).any()
    assert (batch.dtypes.iloc[2:] == "float64").all()
    assert batch.iloc[:2, 2:].values.tolist() == values[:2]
    assert batch.iloc[2:, 2:].isna().all().all()


@pytest.mark.parametrize("failed", ["openaq", "openmeteo", "both", "malformed"])
def test_cached_cycle_failure_isolation(tmp_path, failed):
    session = Mock()
    session.get.return_value = _FakeResponse(200, _locations_payload())
    discover_vietnam_stations(
        "dummy",
        output_dir=tmp_path,
        now_utc=NOW,
        rate_limiter=SlidingWindowRateLimiter(),
        session=session,
    )
    times = pd.date_range(START, periods=4, freq="h")

    def get(url, **kwargs):
        assert not url.endswith("locations")
        source = "openmeteo" if url == "https://api.open-meteo.com/v1/forecast" else "openaq"
        if failed in ("both", source):
            raise requests.Timeout("private-marker")
        if source == "openmeteo":
            return _FakeResponse(200, _openmeteo_payload(times.strftime("%Y-%m-%dT%H:%M").tolist()))
        return _FakeResponse(
            200, {"results": [None] if failed == "malformed" else [_reading(t, 45) for t in times]}
        )

    session.get.side_effect = get
    result = run_live_ingest_cycle(
        api_key="dummy",
        now_utc=NOW,
        output_dir=tmp_path,
        lookback_hours=4,
        station_ids=None if failed == "both" else ["1001"],
        sleep_fn=lambda _: None,
        session=session,
    )
    assert result.partitions_updated == [
        "date=2026-12-24/data.parquet",
        "date=2026-12-25/data.parquet",
    ]
    data = pd.concat([pd.read_parquet(tmp_path / p) for p in result.partitions_updated])
    assert len(data) == (8 if failed == "both" else 4)
    assert result.failed_calls_count == (4 if failed == "both" else 1)
    if failed == "openmeteo":
        assert data.pm25_ug_m3.eq(45).all() and not result.missing_hours_by_station
    else:
        assert data.pm25_ug_m3.isna().all()
        assert sum(map(len, result.missing_hours_by_station.values())) == len(data)
    if failed in ("openmeteo", "both"):
        assert data.iloc[:, 3:].isna().all().all()
    else:
        assert data.temperature_c.eq(26.5).all()
    assert "private-marker" not in (tmp_path / "ingest_runs.jsonl").read_text()


def test_daemon_and_report_flags(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("OPENAQ_API_KEY", "dummy")
    with (
        patch(
            "ingest.live_vietnam_ingest.run_live_ingest_cycle",
            side_effect=[RuntimeError(), KeyboardInterrupt()],
        ) as cycle,
        patch("ingest.live_vietnam_ingest.time.sleep") as sleep,
        pytest.raises(KeyboardInterrupt),
    ):
        main(["--daemon"])
    assert cycle.call_count == 2
    sleep.assert_called_once()
    with pytest.raises(SystemExit) as exc:
        main(["--report", "--from-r2", "--from-local"])
    assert exc.value.code == 2
    monkeypatch.setenv("SHARED_S3_BUCKET", "test")
    with patch("ingest.live_vietnam_storage.create_s3_client", return_value=_FakeS3Client()):
        assert main(["--report", "--from-r2", "--json", "--output-dir", str(tmp_path)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["source"] == "r2" and report["total_rows"] == 0


def _observations(hours):
    times = pd.date_range(START, periods=hours, freq="h")
    return pd.DataFrame(
        {"station_id": "1001", "event_time": times, **dict.fromkeys(FEATURE_COLUMNS[2:], 45.0)}
    )


@pytest.mark.parametrize("hours,gap", [(10, None), (48, None), (72, None), (72, 36), (72, 24)])
def test_report_span_and_run_filter(hours, gap):
    data = _observations(hours)
    times = data.event_time
    span = min(hours, 48)
    start = times.iloc[-span]
    end = times.iloc[-1] + pd.Timedelta(hours=1)
    if gap is not None:
        data = data.drop(index=gap)
    data = pd.concat([data, data.tail(5).assign(station_id="new")])

    def run(rid, a, b):
        return dict(
            run_id=rid,
            window_start_utc=a.isoformat(),
            window_end_utc=b.isoformat(),
            failed_calls=[{"source": "openaq"}, {"source": "openmeteo"}],
        )

    step = pd.Timedelta(hours=1)
    current = run("current", start - step, start + step)
    runs = [current, current, run("old", start - step, start), run("future", end, end + step)]
    with patch(
        "ingest.live_vietnam_report.load_r2_observations_and_runs",
        return_value=(data, runs, len(data)),
    ):
        report = generate_ingest_report()
    covered = span - int(gap is not None)
    assert report["span_hours"] == span and report["hours_covered"] == covered
    assert pd.Timestamp(report["window_start_utc"]) == start
    assert pd.Timestamp(report["window_end_exclusive_utc"]) == end
    assert report["total_rows"] == covered + 5 and report["max_rows_per_hour"] == 2
    assert report["min_rows_per_hour"] == int(gap is None)
    assert report["avg_rows_per_hour"] == round((covered + 5) / span, 2)
    assert report["missing_per_station"]["new"]["missing_pct"] == round(100 * (span - 5) / span, 2)
    assert report["missing_per_station"]["1001"]["missing_pct"] == round(
        100 * (span - covered) / span, 2
    )
    assert report["total_runs"] == 1 and report["total_failed_calls"] == 2
    assert report["failed_calls_by_source"] == {"openaq": 1, "openmeteo": 1}


def test_r2_conditional_write_and_pagination():
    client = _FakeS3Client()
    frame = _observations(6)
    rid = "20261231T231000Z"
    base = f"raw/vietnam_live/2026-12/runs/run={rid}"
    first = base + "/observations.parquet"
    # Simulate another writer winning after the existence check.
    original = frame.to_parquet(index=False)
    client.objects["b", first] = original
    client.objects["b", base + "/run_summary.json"] = json.dumps({"run_id": rid}).encode()
    client.head_object = Mock(side_effect=ClientError({"Error": {"Code": "404"}}, "HeadObject"))
    for i in range(1, 11):
        keys = upload_run_to_r2(
            frame.assign(pm25_ug_m3=45 + i),
            {"run_id": rid},
            r2_prefix="raw/vietnam_live",
            s3_client=client,
            bucket="b",
        )
        assert keys == [
            f"{base}-{i}/{name}" for name in ("observations.parquet", "run_summary.json")
        ]
    assert client.objects["b", first] == original
    for i in range(1000):
        client.objects["b", f"raw/vietnam_live/2026-01/runs/run={i}/other"] = b""
    assert _r2_run_sort_key(keys[0]) < _r2_run_sort_key(
        "raw/vietnam_live/2027-01/runs/run=20270101T001000Z/observations.parquet"
    )
    legacy = "raw/vietnam_live/runs/run=20261230T231000Z"
    client.objects["b", legacy + "/observations.parquet"] = original
    client.objects["b", legacy + "/run_summary.json"] = b'{"run_id":"old"}'
    obs, runs, raw = load_r2_observations_and_runs(s3_client=client, bucket="b")
    assert len(runs) == 12 and raw == 72 and obs.pm25_ug_m3.eq(55).all()


def test_six_hour_overlap_72_runs():
    client = _FakeS3Client()
    data = _observations(77)
    for i in range(72):
        frame = data.iloc[i : i + 6].copy()
        if i == 0:
            frame.iloc[1, 2] = np.nan
        if i == 1:
            frame.iloc[1, 2] = np.nan
        if i >= 1:
            frame.loc[frame.index == 3, "pm25_ug_m3"] = 46.2
        rid = (END + pd.Timedelta(hours=i)).strftime("%Y%m%dT%H%M%SZ")
        upload_run_to_r2(
            frame, {"run_id": rid}, r2_prefix="raw/vietnam_live", s3_client=client, bucket="b"
        )
    obs, runs, raw = load_r2_observations_and_runs(s3_client=client, bucket="b")
    assert raw == 432 and len(runs) == 72 and len(obs) == 77
    assert obs.pm25_ug_m3.iloc[1:4].tolist() == [45, 45, 46.2]


def test_incomplete_r2_upload_and_minio_skip(tmp_path, caplog):
    client = _FakeS3Client()
    client.objects[
        "b", "raw/vietnam_live/2026-12/runs/run=20261231T231000Z/observations.parquet"
    ] = _observations(1).to_parquet()
    report = generate_ingest_report(r2_client=client, r2_bucket="b")
    assert report["total_rows"] == report["total_runs"] == 0
    assert "Skipping 1 incomplete" in caplog.text
    from ingest.live_vietnam_storage import upload_to_minio

    with (
        patch("ingest.live_vietnam_storage.create_client") as create,
        patch("ingest.live_vietnam_storage.ensure_buckets"),
    ):
        assert (
            upload_to_minio([tmp_path / "data.parquet"], tmp_path / "absent", minio_prefix="vn")
            == []
        )
        create.return_value.upload_file.assert_not_called()


def test_long_retry_preserves_cycle(tmp_path):
    session = Mock()
    session.get.side_effect = [
        _FakeResponse(200, _locations_payload()),
        _FakeResponse(429, headers={"Retry-After": "1200"}),
        _FakeResponse(200, _openmeteo_payload(["2026-12-25T01:00"])),
    ]
    sleep = Mock()
    result = run_live_ingest_cycle(
        api_key="dummy",
        output_dir=tmp_path,
        now_utc=NOW,
        session=session,
        station_ids=["1001"],
        sleep_fn=sleep,
        lookback_hours=1,
    )
    sleep.assert_not_called()
    assert result.rows_written == 1 and result.failed_calls_count == 1
    assert result.failed_calls[0]["error_type"] == "Timeout"
