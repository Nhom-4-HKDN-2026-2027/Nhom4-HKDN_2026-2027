import json
from urllib.error import URLError

import pandas as pd
import pytest

from scripts import capture_sprint4_serving as api

H = pd.Timestamp("2020-01-01T17:00Z")


def data():
    return pd.DataFrame(
        [
            dict.fromkeys(api.FEATURE_COLUMNS)
            | dict(station_id=s, event_time=H + n * api.HOUR, pm25_ug_m3=v)
            for s, n, v in [("A", -24, 4), ("A", -3, 6), ("B", -1, 8), ("A", 0, 10), ("A", 1, 99)]
        ]
    )


def test_exact_offsets():
    (p,) = api.requests_at(data(), H)
    f = p["features"][0]
    assert [f["pm25_lag_%dh" % k] for k in (1, 3, 24)] == [None, 6, 4]
    assert (f["hour"], f["weekday"], f["month"]) == (0, 3, 1)
    assert f["pm25_ug_m3"] == 10
    json.dumps(p, allow_nan=False)


def test_restart_and_no_backfill(tmp_path, monkeypatch):
    calls = []

    def predict(url, payload):
        calls.append(payload)
        return dict(status="success", predictions=[12], target_time=(H + api.HOUR).isoformat())

    monkeypatch.setattr(api, "predict", predict)
    path = tmp_path / "out"
    c = api.Capture(path, "url")
    c.run(data(), H)
    assert not calls
    assert c.run(data(), H, replay=True) == 0
    api.Capture(path, "url").run(data(), H, replay=True)
    assert len(calls) == 1
    assert json.loads(path.read_text())["request"] == calls[0]


@pytest.mark.parametrize("value,delta", [(1, 2), (-1, 1), (float("nan"), 1), (None, 1)])
def test_retry_failures(tmp_path, monkeypatch, value, delta):
    def predict(url, payload):
        if value is None:
            raise URLError("offline")
        return dict(
            status="success", predictions=[value], target_time=(H + delta * api.HOUR).isoformat()
        )

    monkeypatch.setattr(api, "predict", predict)
    c = api.Capture(tmp_path / "out", "url")
    assert c.run(data(), H, replay=True) == 1
    assert not c.path.exists() and not c.seen


def test_partial(tmp_path):
    path = tmp_path / "out"
    path.write_text("{")
    with pytest.raises(ValueError, match="Incomplete"):
        api.Capture(path, "url")


@pytest.mark.parametrize("now", ["2026-01-02T10:10:00+07:00", "2026-01-02T00:10:00Z"])
def test_ingest_to_delayed_label(tmp_path, monkeypatch, now):
    import sys

    from ingest.live_vietnam_storage import write_idempotent_partitions
    from scripts.export_sprint4_live import StationFeed
    from scripts.sprint4_vietnam_source import VietnamPartitions

    clock = pd.Timestamp(now).tz_convert("UTC")
    target = clock.floor("h")
    base = target - api.HOUR
    monkeypatch.setattr(api, "utc_now", lambda: clock)
    log = tmp_path / "live.jsonl"
    monkeypatch.setattr(
        sys, "argv", ["capture", "--partitions", str(tmp_path), "--captures", str(log), "--once"]
    )

    def put(hour, value):
        row = ["HN", hour, value, 25.0, 70.0, 2.0, 90.0, 0.0]
        write_idempotent_partitions(pd.DataFrame([row], columns=api.FEATURE_COLUMNS), tmp_path)

    calls = []

    def predict(url, payload):
        calls.append(payload)
        return dict(status="success", predictions=[18], target_time=target.isoformat())

    monkeypatch.setattr(api, "predict", predict)
    put(base - api.HOUR, 14.0)
    with pytest.raises(ValueError, match="last closed hour"):
        api.main()
    put(base, 16.0)
    api.main()
    api.main()
    assert len(calls) == 1
    assert calls[0]["timestamp"] == base.isoformat()
    assert calls[0]["features"][0]["pm25_lag_1h"] == 14
    assert json.loads(log.read_text())["received_at"] == clock.isoformat()
    feed = StationFeed(clock=lambda: clock.timestamp())
    reader = VietnamPartitions(tmp_path, feed, log)
    reader.poll()
    assert not feed.stats
    clock += api.HOUR
    put(target, 20.0)
    reader.poll()
    assert feed.latest["HN"] == (target.timestamp(), 18, 16, 20)
    assert feed.stats == {"HN": (1, 2, 4)}
    # Even a fresh file must not backfill a known label across UTC midnight.
    clock -= api.HOUR
    api.Capture(tmp_path / "second", "url").run(api.read_window(tmp_path, base), base)
    assert len(calls) == 1


def test_response_crossing_hour_is_discarded(tmp_path, monkeypatch):
    clock = H + api.HOUR + pd.Timedelta(minutes=59)
    monkeypatch.setattr(api, "utc_now", lambda: clock)

    def predict(url, payload):
        nonlocal clock
        clock += pd.Timedelta(minutes=1)
        return dict(status="success", predictions=[12], target_time=(H + api.HOUR).isoformat())

    monkeypatch.setattr(api, "predict", predict)
    c = api.Capture(tmp_path / "out", "url")
    assert c.run(data().query("event_time <= @H"), H) == 1
    assert not c.path.exists()
