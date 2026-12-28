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
