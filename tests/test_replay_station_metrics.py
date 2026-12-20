import sys
from unittest.mock import Mock

import pandas as pd
import pytest

from scripts import replay_prediction_metrics as replay


def sample_frame():
    start = pd.Timestamp("2016-01-01T00:00:00Z")
    return pd.DataFrame(
        [
            {
                "station_id": station,
                "event_time": start + pd.Timedelta(hours=hour),
                "target_time": start + pd.Timedelta(hours=hour + 1),
                "pm25_ug_m3": 10.0,
                "actual": 10.0,
            }
            for hour in range(3)
            for station in ("station_A", "station_B")
        ]
    )


@pytest.mark.parametrize(("delay", "matched"), [(0, 4), (1, 2)])
def test_delayed_metrics_keep_prediction_station(monkeypatch, capsys, delay, matched):
    frame = sample_frame()
    monkeypatch.setattr(replay.pd, "read_parquet", lambda *args, **kwargs: frame.copy())
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "replay",
            "--limit",
            "6",
            "--label-delay-hours",
            str(delay),
            "--pace-seconds",
            "0",
        ],
    )

    def fake_request(url, payload=None):
        if url.endswith("/health"):
            return {
                "model_loaded": True,
                "model_name": "test-model",
                "model_version": "1",
            }
        station = payload["features"][0]["station_id"]
        return {
            "model_name": "test-model",
            "model_version": "1",
            "predictions": [15.0 if station == "station_A" else 25.0],
        }

    monkeypatch.setattr(replay, "request_json", fake_request)
    monkeypatch.setattr(replay.time, "sleep", Mock())

    absolute, squared, label_delay = Mock(), Mock(), Mock()
    meter = Mock()
    meter.create_histogram.side_effect = [absolute, squared, label_delay]
    provider = Mock()
    provider.get_meter.return_value = meter

    monkeypatch.setattr(replay, "OTLPMetricExporter", Mock())
    monkeypatch.setattr(replay, "PeriodicExportingMetricReader", Mock())
    monkeypatch.setattr(replay, "MeterProvider", Mock(return_value=provider))

    replay.main()

    for instrument in (absolute, squared, label_delay):
        assert instrument.record.call_count == matched
        stations = [call.args[1]["station_id"] for call in instrument.record.call_args_list]
        assert stations.count("station_A") == matched // 2
        assert stations.count("station_B") == matched // 2

    for call in absolute.record.call_args_list:
        value, attributes = call.args
        expected = 5.0 if attributes["station_id"] == "station_A" else 15.0
        assert value == expected
        assert attributes["model_name"] == "test-model"

    for call in squared.record.call_args_list:
        value, attributes = call.args
        expected = 25.0 if attributes["station_id"] == "station_A" else 225.0
        assert value == expected

    for call in label_delay.record.call_args_list:
        assert call.args[0] == delay * 3600

    assert f"FINAL created=6 matched={matched} pending={6 - matched}" in capsys.readouterr().out


@pytest.mark.parametrize("station", [None, "", "   ", 42])
def test_invalid_station_is_rejected_before_api_call(monkeypatch, station):
    frame = sample_frame()
    frame.loc[0, "station_id"] = station
    monkeypatch.setattr(replay.pd, "read_parquet", lambda *args, **kwargs: frame.copy())
    monkeypatch.setattr(sys, "argv", ["replay"])
    request = Mock()
    monkeypatch.setattr(replay, "request_json", request)

    with pytest.raises(ValueError, match="station_id"):
        replay.main()

    request.assert_not_called()


@pytest.mark.parametrize("column", ["event_time", "target_time"])
def test_naive_timestamp_rejected_before_api(monkeypatch, column):
    frame = sample_frame()
    frame[column] = frame[column].dt.tz_localize(None)
    monkeypatch.setattr(replay.pd, "read_parquet", lambda path: frame)
    monkeypatch.setattr(sys, "argv", ["replay"])
    monkeypatch.setattr(replay, "request_json", Mock(side_effect=AssertionError))
    with pytest.raises(ValueError, match="timezone"):
        replay.main()
