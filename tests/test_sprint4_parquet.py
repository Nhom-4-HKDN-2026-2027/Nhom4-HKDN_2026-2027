"""The Vietnam adapter must treat hourly upserts and delayed observations idempotently."""

import json
from datetime import datetime

import pandas as pd
import pytest

from ingest.feature_contract import FEATURE_COLUMNS
from scripts.check_sprint4_parquet import check_sample
from scripts.export_sprint4_live import StationFeed
from scripts.sprint4_vietnam_source import VietnamPartitions, prediction_event

T = "2026-01-02T00:00:00Z"
HOUR = datetime.fromisoformat(T).timestamp()


def observation(**changes):
    row = dict(zip(FEATURE_COLUMNS, ["HN", T, 20.0, 25.0, 70.0, 2.0, 90.0, 0.0], strict=True))
    return {**row, **changes}


def capture(station="HN"):
    return {
        "request": {
            "timestamp": "2026-01-02T06:00:00+07:00",
            "features": [{"station_id": station, "pm25_ug_m3": 16.0}],
        },
        "response": {"status": "success", "target_time": T, "predictions": [18.0]},
    }


def partition(root, *rows):
    folder = root / "date=2026-01-02"
    folder.mkdir(exist_ok=True)
    path = folder / "data.parquet"
    temp = folder / "data.parquet.tmp"
    pd.DataFrame(rows).to_parquet(temp, index=False, compression="snappy")
    temp.replace(path)
    return path


@pytest.fixture
def feed():
    return StationFeed(clock=lambda: HOUR + 3600)


@pytest.mark.parametrize("label_first", [True, False])
def test_delayed_pair_rotation_and_revision(tmp_path, feed, label_first):
    log = tmp_path / "captures.jsonl"
    reader = VietnamPartitions(tmp_path, feed, log)
    msg = json.dumps(capture())
    if label_first:
        partition(tmp_path, observation())
    else:
        log.write_text(msg + "\n")
    reader.poll()
    assert not feed.stats
    path = partition(tmp_path, observation(), observation(station_id="HCM", pm25_ug_m3=50))
    before = path.read_bytes()
    log.write_text(msg + "\n")
    reader.poll()
    reader.poll()
    assert path.read_bytes() == before
    assert feed.stats == {"HN": (1, 2, 4)}
    rotated = tmp_path / "new.jsonl"
    rotated.write_text(msg + "\n" + json.dumps(capture("HCM")) + "\n")
    rotated.replace(log)
    partition(tmp_path, observation(pm25_ug_m3=15), observation(station_id="HCM", pm25_ug_m3=50))
    reader.poll()
    assert feed.stats == {"HN": (1, 3, 1), "HCM": (1, 32, 34)}
    assert feed.latest["HN"] == (HOUR, 18, 16, 15)
    restarted = StationFeed(clock=feed.clock)
    VietnamPartitions(tmp_path, restarted, log).poll()
    assert restarted.stats == feed.stats


def test_partial_and_malformed_lines(tmp_path, feed):
    log = tmp_path / "events.jsonl"
    partition(tmp_path, observation())
    reader = VietnamPartitions(tmp_path, feed, log)
    log.write_bytes(b"bad json\n{}\n" + json.dumps(capture()).encode())
    reader.poll()
    assert not feed.stats
    with log.open("ab") as f:
        f.write(b"\n")
    reader.poll()
    assert feed.stats["HN"] == (1, 2, 4)


def test_independent_watermarks_and_future(tmp_path, feed):
    partition(
        tmp_path,
        observation(pm25_ug_m3=None),
        observation(event_time="2026-01-02T01:00:00Z", temperature_c=None),
        observation(event_time="2026-01-02T02:00:00Z"),
    )
    reader = VietnamPartitions(tmp_path, feed)
    reader.poll()
    assert feed.ingest == {"openaq": HOUR + 3600, "openmeteo": HOUR}
    assert ("HN", HOUR) not in feed.pairs
    feed.clock = lambda: HOUR + 7200
    reader.poll()
    assert feed.ingest == {"openaq": HOUR + 7200, "openmeteo": HOUR + 7200}


@pytest.mark.parametrize(
    "bad",
    [
        [observation(), observation()],
        [observation(event_time="2026-01-02T00:01:00Z")],
        [observation(event_time="2026-01-02T00:00:00")],
        [observation(event_time="2026-01-01T23:00:00Z")],
        [observation(station_id=" ")],
        [{"station_id": "missing"}],
        [observation(pm25_ug_m3=float("inf"))],
    ],
)
def test_bad_partition_retried(tmp_path, feed, bad):
    partition(tmp_path, *bad)
    reader = VietnamPartitions(tmp_path, feed)
    reader.poll()
    assert not reader.seen and not feed.ingest
    partition(tmp_path, observation())
    reader.poll()
    assert feed.ingest["openaq"] == HOUR


def test_corrupt_partition_does_not_hide_healthy_day(tmp_path, feed):
    path = partition(tmp_path, observation())
    path.write_bytes(b"partial")
    reader = VietnamPartitions(tmp_path, feed)
    other = tmp_path / "date=2026-01-01"
    other.mkdir()
    pd.DataFrame([observation(event_time="2026-01-01T23:00:00Z")]).to_parquet(
        other / "data.parquet"
    )
    reader.poll()
    assert feed.ingest["openaq"] == HOUR - 3600
    partition(tmp_path, observation())
    reader.poll()
    assert feed.ingest["openaq"] == HOUR


@pytest.mark.parametrize(
    "change", [{"status": "failed"}, {"predictions": []}, {"predictions": [2, 3]}]
)
def test_prediction_rejects_ambiguous_response(change):
    row = capture()
    row["response"].update(change)
    with pytest.raises(ValueError):
        prediction_event(row)


@pytest.mark.parametrize(
    "bad",
    [
        {"precipitation_mm": -1},
        {"wind_speed_m_s": -1},
        {"wind_direction_deg": 361},
        {"relative_humidity_pct": 101},
    ],
)
def test_invalid_weather_does_not_refresh_it(tmp_path, feed, bad):
    partition(tmp_path, observation(**bad))
    VietnamPartitions(tmp_path, feed).poll()
    assert feed.ingest == {"openaq": HOUR}


def test_old_revision_keeps_latest(tmp_path, feed):
    feed.accept(prediction_event(capture()))
    feed.accept(
        dict(
            kind="prediction",
            station_id="HN",
            event_time=T,
            target_time="2026-01-02T01:00:00Z",
            prediction=22,
            current_pm25=20,
        )
    )
    recent = observation(event_time="2026-01-02T01:00:00Z", pm25_ug_m3=24)
    partition(tmp_path, observation(), recent)
    reader = VietnamPartitions(tmp_path, feed)
    reader.poll()
    partition(tmp_path, observation(pm25_ug_m3=18), recent)
    reader.poll()
    assert feed.latest["HN"] == (HOUR + 3600, 22, 20, 24)
    assert feed.stats["HN"] == (2, 2, 6)


def test_sample_against_independent_join(tmp_path):
    result = check_sample(tmp_path)
    assert len(result) == 47
    assert sum(v for k, v in result.items() if k[0] == "matched_hours") == 791


def test_hourly_ingest_backfill_and_correction(tmp_path, feed):
    from ingest.live_vietnam_client import StationTarget
    from ingest.live_vietnam_storage import build_live_hourly_batch, write_idempotent_partitions

    station = StationTarget("Hanoi", "HN", "test", 1001, 21.0, 105.0)
    feed.accept(prediction_event(capture()))
    reader = VietnamPartitions(tmp_path, feed)
    start = pd.Timestamp(T)
    wx = pd.DataFrame([observation()]).drop(columns="pm25_ug_m3")
    wx["event_time"] = start

    def cycle(value):
        pm = wx[["station_id", "event_time"]].assign(pm25_ug_m3=value)
        batch = build_live_hourly_batch(
            [station], [pm], [wx], window_start=start, window_end=start + pd.Timedelta(hours=1)
        )
        write_idempotent_partitions(batch, tmp_path)
        reader.poll()

    cycle(float("nan"))
    assert feed.ingest == {"openmeteo": HOUR}
    assert not feed.stats
    cycle(20.0)
    cycle(20.0)
    cycle(float("nan"))
    assert feed.stats == {"HN": (1, 2, 4)}
    assert feed.ingest["openaq"] == HOUR
    cycle(21.0)
    assert feed.stats == {"HN": (1, 3, 5)}


def test_default_live_root(tmp_path, monkeypatch):
    from scripts import export_sprint4_live as live

    monkeypatch.setattr(live, "DEFAULT_OUTPUT_DIR", tmp_path)
    monkeypatch.setattr("sys.argv", ["export", "--partitions", "--sample"])
    with pytest.raises(SystemExit) as exc:
        live.main()
    assert exc.value.code == 2


def test_grafana_empty_frame_is_retryable(monkeypatch):
    from scripts import check_sprint4_local as check

    valid = {"schema": {"fields": [{}]}, "data": {"values": [[0]]}}
    results = iter(
        [{"frames": [{"schema": {"fields": []}}]}, {"frames": [valid]}, {"error": "bad query"}]
    )
    monkeypatch.setattr(check, "api", lambda *args: {"results": {"A": next(results)}})
    monkeypatch.setattr(check.time, "sleep", lambda seconds: None)
    assert check.query({"expr": "vn_pending_hours"}) == [valid]
    with pytest.raises(RuntimeError, match="bad query"):
        check.query({"expr": "invalid"})


def test_grafana_wait_expires(monkeypatch):
    from scripts import check_sprint4_local as check

    ticks = iter([0, 46])
    monkeypatch.setattr(check.time, "monotonic", lambda: next(ticks))
    monkeypatch.setattr(check, "api", lambda *args: {"results": {"A": {"frames": []}}})
    with pytest.raises(RuntimeError, match="No Grafana data"):
        check.query({"expr": "vn_pending_hours"})
