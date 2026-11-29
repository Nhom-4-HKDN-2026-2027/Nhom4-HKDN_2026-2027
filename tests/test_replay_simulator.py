"""Offline unit and contract tests for ingest/replay_simulator.py."""

import io
import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from ingest.feature_contract import FEATURE_COLUMNS
from ingest.replay_simulator import (
    LABEL_COLUMNS,
    build_delayed_label_schedule,
    iter_hourly_replay,
    load_beijing_from_minio,
    load_from_local_parquet,
    load_vietnam_csvs,
    read_available_labels,
    run_replay,
)

ROOT = Path(__file__).resolve().parents[1]


def _make_hourly_frame(
    start: str = "2016-01-01T00:00:00Z",
    hours: int = 96,
    stations: tuple[str, ...] = ("beijing_Aotizhongxin", "beijing_Dongsi"),
) -> pd.DataFrame:
    times = pd.date_range(start, periods=hours, freq="h", tz="UTC")
    rows = []
    for station in stations:
        for i, ts in enumerate(times):
            rows.append(
                {
                    "station_id": station,
                    "event_time": ts,
                    "pm25_ug_m3": float(20 + i),
                    "temperature_c": 5.0,
                    "relative_humidity_pct": 50.0,
                    "wind_speed_m_s": 1.5,
                    "wind_direction_deg": 90.0,
                    "precipitation_mm": 0.0,
                }
            )
    return pd.DataFrame(rows, columns=FEATURE_COLUMNS)


@pytest.mark.parametrize("delay_hours", [0, 24, 72])
def test_delayed_label_schedule_and_no_future_leakage(delay_hours):
    obs = _make_hourly_frame(hours=100)
    start = "2016-01-01T00:00:00Z"
    end = "2016-01-05T00:00:00Z"  # 96 hours

    schedule = build_delayed_label_schedule(obs, start, end, delay_hours=delay_hours)
    assert list(schedule.columns) == LABEL_COLUMNS
    assert (schedule["delay_hours"] == delay_hours).all()
    assert (
        schedule["label_available_at"] - schedule["target_time"] == pd.Timedelta(hours=delay_hours)
    ).all()

    steps = list(iter_hourly_replay(obs, start, end, delay_hours=delay_hours, speed=0.0))
    assert len(steps) == 96
    for step in steps:
        assert list(step.hourly_batch.columns) == FEATURE_COLUMNS
        assert (step.hourly_batch["event_time"] == step.sim_time).all()
        if not step.released_labels.empty:
            assert (step.released_labels["label_available_at"] == step.sim_time).all()
            assert (
                step.released_labels["target_time"] + pd.Timedelta(hours=delay_hours)
                == step.sim_time
            ).all()

    # First released label must appear at start + horizon(1h) + delay_hours.
    first_release_idx = next(i for i, s in enumerate(steps) if not s.released_labels.empty)
    assert first_release_idx == 1 + delay_hours


def test_speed_pacing_calls_sleep_between_hours():
    obs = _make_hourly_frame(hours=6)
    sleeps: list[float] = []
    steps = list(
        iter_hourly_replay(
            obs,
            "2016-01-01T00:00:00Z",
            "2016-01-01T05:00:00Z",
            delay_hours=0,
            speed=10.0,
            sleep_fn=sleeps.append,
        )
    )
    assert len(steps) == 5
    assert len(sleeps) == 4
    assert all(val == pytest.approx(0.1) for val in sleeps)


def test_run_replay_writes_feature_ready_parquet_and_manifest(tmp_path):
    obs = _make_hourly_frame(hours=80)
    out_dir = tmp_path / "replay_out"
    summary = run_replay(
        obs,
        out_dir,
        start_utc="2016-01-01T00:00:00Z",
        end_utc="2016-01-04T00:00:00Z",  # 72 hours
        source_type="unit_test",
        delay_hours=24,
        write_per_hour_files=True,
    )

    assert summary.total_hours_simulated == 72
    assert summary.total_batch_rows == 72 * 2
    # 72 hours simulated; labels for target_time in [01:00..2016-01-02T23:00] (47 hours) release by 2016-01-03T23:00
    assert summary.total_released_labels == 47 * 2
    assert summary.total_pending_labels == (72 - 47) * 2
    assert summary.batch_columns == FEATURE_COLUMNS
    assert summary.label_columns == LABEL_COLUMNS

    batches = pd.read_parquet(out_dir / "hourly_batches.parquet")
    labels = pd.read_parquet(out_dir / "delayed_labels.parquet")
    manifest = json.loads((out_dir / "replay_manifest.json").read_text(encoding="utf-8"))

    assert list(batches.columns) == FEATURE_COLUMNS
    assert list(labels.columns) == LABEL_COLUMNS
    assert manifest["delay_hours"] == 24
    assert len(list((out_dir / "hourly_batches").glob("hour=*.parquet"))) == 72
    assert len(list((out_dir / "delayed_labels").glob("hour=*.parquet"))) == 47

    available = read_available_labels(
        out_dir / "delayed_labels.parquet", as_of_utc="2016-01-02T05:00:00Z"
    )
    assert (available["label_available_at"] <= pd.Timestamp("2016-01-02T05:00:00Z")).all()
    assert len(available) == 5 * 2  # 01:00..05:00 on Jan 2


def test_load_beijing_from_minio_filters_only_needed_years():
    obs_2015 = _make_hourly_frame(start="2015-12-31T00:00:00Z", hours=24, stations=("beijing_A",))
    obs_2016 = _make_hourly_frame(start="2016-01-01T00:00:00Z", hours=48, stations=("beijing_A",))

    buf_2015 = io.BytesIO()
    obs_2015.to_parquet(buf_2015, index=False)
    buf_2016 = io.BytesIO()
    obs_2016.to_parquet(buf_2016, index=False)

    manifest = {
        "sha256_checksum": {
            "year=2015/station_id=beijing_A/data.parquet": "aaa",
            "year=2016/station_id=beijing_A/data.parquet": "bbb",
        }
    }
    objects = {
        "beijing_pm25/manifest.json": json.dumps(manifest).encode("utf-8"),
        "beijing_pm25/year=2015/station_id=beijing_A/data.parquet": buf_2015.getvalue(),
        "beijing_pm25/year=2016/station_id=beijing_A/data.parquet": buf_2016.getvalue(),
    }
    requested_keys: list[str] = []

    def fake_get_object(Bucket, Key):
        requested_keys.append(Key)
        return {"Body": io.BytesIO(objects[Key])}

    client = Mock()
    client.get_object.side_effect = fake_get_object

    loaded = load_beijing_from_minio(
        "2016-01-01T00:00:00Z",
        "2016-01-02T00:00:00Z",
        client=client,
    )
    assert "beijing_pm25/year=2015/station_id=beijing_A/data.parquet" not in requested_keys
    assert "beijing_pm25/year=2016/station_id=beijing_A/data.parquet" in requested_keys
    assert list(loaded.columns) == FEATURE_COLUMNS
    assert len(loaded) == 25  # 24 replay hours + 1 trailing horizon hour


def test_same_8_column_pipeline_works_with_vietnam_and_beijing_samples(tmp_path):
    vn_obs = load_vietnam_csvs(
        ROOT / "data/sample/openaq_pm25_hanoi_hcmc.csv",
        ROOT / "data/sample/openmeteo_weather_hanoi_hcmc.csv",
        "2025-11-15T00:00:00Z",
        "2025-11-18T00:00:00Z",
    )
    bj_obs = load_from_local_parquet(
        ROOT / "data/sample/beijing_multisite_features.csv",
        "2015-11-15T00:00:00Z",
        "2015-11-18T00:00:00Z",
    )

    vn_summary = run_replay(
        vn_obs,
        tmp_path / "vn_replay",
        start_utc="2025-11-15T00:00:00Z",
        end_utc="2025-11-18T00:00:00Z",
        source_type="vietnam_csv",
        delay_hours=24,
    )
    bj_summary = run_replay(
        bj_obs,
        tmp_path / "bj_replay",
        start_utc="2015-11-15T00:00:00Z",
        end_utc="2015-11-18T00:00:00Z",
        source_type="beijing_csv",
        delay_hours=24,
    )

    vn_batches = pd.read_parquet(vn_summary.hourly_batches_file)
    bj_batches = pd.read_parquet(bj_summary.hourly_batches_file)
    assert list(vn_batches.columns) == list(bj_batches.columns) == FEATURE_COLUMNS
    assert vn_batches.dtypes.astype(str).to_dict() == bj_batches.dtypes.astype(str).to_dict()
    assert vn_summary.total_released_labels > 0
    assert bj_summary.total_released_labels > 0


@pytest.mark.parametrize(
    "kwargs",
    [
        {"start_utc": "2016-01-01T00:00:00", "end_utc": "2016-01-02T00:00:00Z"},
        {"start_utc": "2016-01-02T00:00:00Z", "end_utc": "2016-01-01T00:00:00Z"},
        {"start_utc": "2016-01-01T00:30:00Z", "end_utc": "2016-01-02T00:00:00Z"},
        {"delay_hours": -1},
        {"speed": -2.0},
    ],
)
def test_invalid_replay_parameters_rejected(kwargs):
    obs = _make_hourly_frame(hours=24)
    params = {
        "start_utc": "2016-01-01T00:00:00Z",
        "end_utc": "2016-01-02T00:00:00Z",
        "delay_hours": 0,
        "speed": 0.0,
        **kwargs,
    }
    with pytest.raises(ValueError):
        list(iter_hourly_replay(obs, **params))
