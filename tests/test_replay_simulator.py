"""Unit, live-hourly, fair-scoring, adapter, and dbt integration tests for replay_simulator."""

import hashlib
import io
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import Mock, patch

import duckdb
import numpy as np
import pandas as pd
import pytest

from ingest.feature_contract import FEATURE_COLUMNS
from ingest.replay_simulator import (
    DEFAULT_WINDOW_CONFIG,
    LABEL_COLUMNS,
    ReplaySummary,
    compute_common_target_cutoff,
    expand_replay_window_runs,
    iter_hourly_replay,
    join_predictions_with_available_labels,
    load_beijing_from_minio,
    load_from_local_parquet,
    load_replay_window_configs,
    load_source_for_replay,
    main,
    read_available_batches,
    read_available_labels,
    run_replay,
)

ROOT = Path(__file__).resolve().parents[1]
DBT_DIR = ROOT / "dbt"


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
def test_delayed_label_schedule_and_scoring_join_at_exact_release_hour(tmp_path, delay_hours):
    obs = _make_hourly_frame(hours=120)
    # Inject one missing PM2.5 target to verify scoring ignores NaN actual labels.
    missing_mask = (obs["station_id"] == "beijing_Dongsi") & (
        obs["event_time"] == pd.Timestamp("2016-01-01T02:00:00Z")
    )
    obs.loc[missing_mask, "pm25_ug_m3"] = np.nan

    start = "2016-01-01T00:00:00Z"
    end = "2016-01-06T00:00:00Z"  # 120 hours
    out_dir = tmp_path / f"replay_{delay_hours}h"
    summary = run_replay(obs, out_dir, start_utc=start, end_utc=end, delay_hours=delay_hours)

    assert summary.total_missing_released_labels == 1
    assert summary.total_valid_released_labels == summary.total_released_labels - 1
    assert summary.common_eval_target_cutoff_utc == "2016-01-03T00:00:00Z"

    # Single target observation to trace across 0h, 24h, 72h:
    target_station = "beijing_Aotizhongxin"
    target_time = pd.Timestamp("2016-01-01T02:00:00Z")  # true value = 22.0
    release_time = target_time + pd.Timedelta(hours=delay_hours)
    one_hour_before = release_time - pd.Timedelta(hours=1)

    predictions = pd.DataFrame(
        {
            "station_id": ["beijing_Aotizhongxin", "beijing_Dongsi"],
            "target_time": [target_time, target_time],
            "predicted_pm25_ug_m3": [21.0, 21.0],
        }
    )

    # 1 hour before release: neither station can match a matured label.
    before_scored = join_predictions_with_available_labels(
        predictions, out_dir / "delayed_labels.parquet", as_of_utc=one_hour_before
    )
    assert len(before_scored) == 0

    # Exactly at release hour: Aotizhongxin matches 22.0; Dongsi (NaN actual) is excluded.
    at_scored = join_predictions_with_available_labels(
        predictions, out_dir / "delayed_labels.parquet", as_of_utc=release_time
    )
    assert len(at_scored) == 1
    assert at_scored.iloc[0]["station_id"] == target_station
    assert at_scored.iloc[0]["target_time"] == target_time
    assert at_scored.iloc[0]["actual_pm25_ug_m3"] == pytest.approx(22.0)

    raw_labels = read_available_labels(
        out_dir / "delayed_labels.parquet", as_of_utc=release_time, drop_missing=False
    )
    valid_labels = read_available_labels(
        out_dir / "delayed_labels.parquet", as_of_utc=release_time, drop_missing=True
    )
    assert list(valid_labels.columns) == LABEL_COLUMNS
    assert len(raw_labels) - len(valid_labels) == 1


def test_common_72h_scoring_cutoff_aligns_0h_24h_72h_evaluations(tmp_path):
    """Verify all three delay tiers score the exact same forecast set before (end - 72h)."""
    obs = _make_hourly_frame(hours=130)  # covers [2016-01-01T00Z, 2016-01-06T10Z)
    start = "2016-01-01T00:00:00Z"
    end = "2016-01-06T00:00:00Z"  # 120 simulated hours; last_sim_time = 2016-01-05T23:00:00Z
    last_sim = "2016-01-05T23:00:00Z"
    cutoff = compute_common_target_cutoff(end, max_delay_hours=72)
    assert cutoff == pd.Timestamp("2016-01-03T00:00:00Z")

    in_window = obs[(obs["event_time"] >= start) & (obs["event_time"] < end)].copy()
    predictions = pd.DataFrame(
        {
            "station_id": in_window["station_id"],
            "target_time": in_window["event_time"] + pd.Timedelta(hours=1),
            "predicted_pm25_ug_m3": in_window["pm25_ug_m3"],
        }
    )

    scored_by_delay = {}
    unfiltered_counts = {}
    for delay in (0, 24, 72):
        out_dir = tmp_path / f"fair_{delay}h"
        summary = run_replay(obs, out_dir, start_utc=start, end_utc=end, delay_hours=delay)
        assert summary.total_pending_labels == (1 + delay) * 2

        unfiltered = join_predictions_with_available_labels(
            predictions, out_dir / "delayed_labels.parquet", as_of_utc=last_sim
        )
        unfiltered_counts[delay] = len(unfiltered)

        fair = join_predictions_with_available_labels(
            predictions,
            out_dir / "delayed_labels.parquet",
            as_of_utc=last_sim,
            target_end_utc=cutoff,
        )
        scored_by_delay[delay] = fair.sort_values(["station_id", "target_time"]).reset_index(
            drop=True
        )

    # Without cutoff, 0h > 24h > 72h; with (end - 72h) cutoff, all three match 72h's exact set!
    assert unfiltered_counts[0] > unfiltered_counts[24] > unfiltered_counts[72]
    assert (
        len(scored_by_delay[0])
        == len(scored_by_delay[24])
        == len(scored_by_delay[72])
        == unfiltered_counts[72]
    )
    for delay in (24, 72):
        pd.testing.assert_frame_equal(
            scored_by_delay[0][["station_id", "target_time", "actual_pm25_ug_m3"]],
            scored_by_delay[delay][["station_id", "target_time", "actual_pm25_ug_m3"]],
        )


def test_read_available_batches_enforces_replay_clock(tmp_path):
    obs = _make_hourly_frame(hours=10)
    out_dir = tmp_path / "clock_test"
    run_replay(
        obs,
        out_dir,
        start_utc="2016-01-01T00:00:00Z",
        end_utc="2016-01-01T08:00:00Z",
        delay_hours=24,
        write_per_hour_files=True,
    )
    cutoff = pd.Timestamp("2016-01-01T03:00:00Z")
    from_file = read_available_batches(out_dir / "hourly_batches.parquet", as_of_utc=cutoff)
    from_dir = read_available_batches(out_dir / "hourly_batches", as_of_utc=cutoff)
    assert len(from_file) == len(from_dir) == 4 * 2  # 00:00..03:00 x 2 stations
    assert (from_file["event_time"] <= cutoff).all()
    pd.testing.assert_frame_equal(from_file, from_dir)


def test_live_consumer_reads_first_batch_while_replay_process_is_running(tmp_path):
    source_csv = tmp_path / "live_input.csv"
    _make_hourly_frame(hours=6).to_csv(source_csv, index=False)
    out_dir = tmp_path / "live_out"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "ingest.replay_simulator",
            "--source",
            "local-parquet",
            "--local-path",
            str(source_csv),
            "--start",
            "2016-01-01T00:00:00Z",
            "--end",
            "2016-01-01T05:00:00Z",
            "--delay-hours",
            "0",
            "--speed",
            "2",  # 0.5s between hours -> ~2.0s total runtime
            "--write-per-hour",
            "--output-dir",
            str(out_dir),
        ],
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        observed_while_running = pd.DataFrame()
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            batches_dir = out_dir / "hourly_batches"
            if batches_dir.is_dir():
                current = read_available_batches(batches_dir)
                if not current.empty and proc.poll() is None:
                    observed_while_running = current
                    break
            time.sleep(0.05)

        assert not observed_while_running.empty, "Expected first batch before replay exited"
        assert list(observed_while_running.columns) == FEATURE_COLUMNS
        assert observed_while_running["event_time"].min() == pd.Timestamp("2016-01-01T00:00:00Z")
        stdout, stderr = proc.communicate(timeout=10)
        assert proc.returncode == 0, stderr or stdout
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


def test_dbt_feature_step_reads_beijing_and_vietnam_replay_outputs(tmp_path):
    # 1. Generate replay outputs for both Beijing and Vietnam (via load_observations)
    bj_obs = load_from_local_parquet(
        ROOT / "data/sample/beijing_multisite_features.csv",
        "2015-11-15T00:00:00Z",
        "2015-11-18T00:00:00Z",
    )
    bj_dir = tmp_path / "bj_replay"
    run_replay(
        bj_obs,
        bj_dir,
        start_utc="2015-11-15T00:00:00Z",
        end_utc="2015-11-18T00:00:00Z",
        source_type="beijing_csv",
        delay_hours=24,
    )

    vn_obs = load_source_for_replay(
        "vietnam_sample",
        "2025-11-15T00:00:00Z",
        "2025-11-18T00:00:00Z",
    )
    vn_dir = tmp_path / "vn_replay"
    run_replay(
        vn_obs,
        vn_dir,
        start_utc="2025-11-15T00:00:00Z",
        end_utc="2025-11-18T00:00:00Z",
        source_type="source:vietnam_sample",
        delay_hours=24,
    )

    dbt_bin = Path(sys.executable).with_name("dbt")
    target_dir = tmp_path / "dbt_target"
    log_dir = tmp_path / "dbt_logs"
    db_path = tmp_path / "test_features.duckdb"
    env = {**os.environ, "DBT_DUCKDB_PATH": str(db_path)}

    def _run_dbt(*dbt_args: str) -> None:
        res = subprocess.run(
            [
                str(dbt_bin),
                *dbt_args,
                "--profiles-dir",
                str(DBT_DIR),
                "--project-dir",
                str(DBT_DIR),
                "--target-path",
                str(target_dir),
                "--log-path",
                str(log_dir),
            ],
            cwd=str(DBT_DIR),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert res.returncode == 0, f"dbt failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    _run_dbt("seed")

    # 2. Run & test dbt on Beijing replay Parquet (with as_of_utc cutoff & local post_hook export)
    bj_features_out = tmp_path / "bj_features_parquet"
    bj_vars = json.dumps(
        {
            "source_mode": "replay_parquet",
            "replay_batches_path": str(bj_dir / "hourly_batches.parquet"),
            "as_of_utc": "2015-11-17T12:00:00Z",
            "features_output_path": str(bj_features_out),
        }
    )
    _run_dbt("run", "--vars", bj_vars)
    _run_dbt("test", "--vars", bj_vars)

    with duckdb.connect(str(db_path), read_only=True) as con:
        bj_features = con.execute("SELECT * FROM pm25_hourly_features").df()
    assert len(bj_features) == 61 * 12  # 2015-11-15T00:00Z..2015-11-17T12:00Z inclusive = 61h
    assert set(bj_features["city"].unique()) == {"Beijing"}
    assert {"pm25_lag_24h", "pm25_rolling_mean_24h", "month", "is_holiday"}.issubset(
        bj_features.columns
    )
    assert any(bj_features_out.rglob("*.parquet"))

    # 3. Run & test dbt on Vietnam replay Parquet
    vn_features_out = tmp_path / "vn_features_parquet"
    vn_vars = json.dumps(
        {
            "source_mode": "replay_parquet",
            "replay_batches_path": str(vn_dir / "hourly_batches.parquet"),
            "features_output_path": str(vn_features_out),
        }
    )
    _run_dbt("run", "--vars", vn_vars)
    _run_dbt("test", "--vars", vn_vars)

    with duckdb.connect(str(db_path), read_only=True) as con:
        vn_features = con.execute("SELECT * FROM pm25_hourly_features").df()
    assert len(vn_features) > 0
    assert set(vn_features["city"].unique()) == {"Hanoi", "HCMC"}
    assert "month" in vn_features.columns

    # 4. Verify legacy split Vietnam sample mode ('vietnam_sample') & include_vietnam UNION ALL
    legacy_vn_vars = json.dumps(
        {
            "source_mode": "vietnam_sample",
            "features_output_path": str(tmp_path / "legacy_vn_parquet"),
        }
    )
    _run_dbt("run", "--vars", legacy_vn_vars)
    _run_dbt("test", "--vars", legacy_vn_vars)

    combined_vars = json.dumps(
        {
            "source_mode": "beijing_sample",
            "include_vietnam": True,
            "features_output_path": str(tmp_path / "combined_parquet"),
        }
    )
    _run_dbt("run", "--vars", combined_vars)
    _run_dbt("test", "--vars", combined_vars)


def test_load_beijing_from_minio_delegates_to_load_observations_with_checksum():
    obs_2015 = _make_hourly_frame(start="2015-12-31T00:00:00Z", hours=24, stations=("beijing_A",))
    obs_2016 = _make_hourly_frame(start="2016-01-01T00:00:00Z", hours=48, stations=("beijing_A",))

    buf_2015 = io.BytesIO()
    obs_2015.to_parquet(buf_2015, index=False)
    bytes_2015 = buf_2015.getvalue()

    buf_2016 = io.BytesIO()
    obs_2016.to_parquet(buf_2016, index=False)
    bytes_2016 = buf_2016.getvalue()

    manifest = {
        "sha256_checksum": {
            "year=2015/station_id=beijing_A/data.parquet": hashlib.sha256(bytes_2015).hexdigest(),
            "year=2016/station_id=beijing_A/data.parquet": hashlib.sha256(bytes_2016).hexdigest(),
        }
    }
    objects = {
        "beijing_pm25/manifest.json": json.dumps(manifest).encode("utf-8"),
        "beijing_pm25/year=2015/station_id=beijing_A/data.parquet": bytes_2015,
        "beijing_pm25/year=2016/station_id=beijing_A/data.parquet": bytes_2016,
    }
    requested_keys: list[str] = []

    def fake_get_object(Bucket, Key):
        requested_keys.append(Key)
        return {"Body": io.BytesIO(objects[Key])}

    client = Mock()
    client.get_object.side_effect = fake_get_object

    with patch("ingest.adapters.beijing.create_client", return_value=client):
        loaded = load_beijing_from_minio(
            "2016-01-01T00:00:00Z",
            "2016-01-02T00:00:00Z",
        )

    assert "beijing_pm25/year=2015/station_id=beijing_A/data.parquet" not in requested_keys
    assert "beijing_pm25/year=2016/station_id=beijing_A/data.parquet" in requested_keys
    assert list(loaded.columns) == FEATURE_COLUMNS
    assert len(loaded) == 25  # 24 replay hours + 1h horizon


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


def test_2016_window_configs_match_agreed_quarters_and_72h_cutoffs():
    specs = load_replay_window_configs(DEFAULT_WINDOW_CONFIG)
    assert list(specs.keys()) == ["q1", "q2", "q3", "q4"]

    expected = {
        "q1": ("2016-01-01T00:00:00Z", "2016-04-01T00:00:00Z", "2016-03-29T00:00:00Z", 2184),
        "q2": ("2016-04-01T00:00:00Z", "2016-07-01T00:00:00Z", "2016-06-28T00:00:00Z", 2184),
        "q3": ("2016-07-01T00:00:00Z", "2016-10-01T00:00:00Z", "2016-09-28T00:00:00Z", 2208),
        "q4": ("2016-10-01T00:00:00Z", "2017-01-01T00:00:00Z", "2016-12-29T00:00:00Z", 2208),
    }
    total_hours = 0
    prev_end: pd.Timestamp | None = None
    for name, (start_utc, end_utc, cutoff_utc, hours) in expected.items():
        spec = specs[name]
        assert spec.source == "beijing"
        assert spec.start_utc == start_utc
        assert spec.end_utc == end_utc
        assert spec.common_eval_target_cutoff_utc == cutoff_utc
        assert spec.delays_hours == (0, 24, 72)
        assert spec.output_dir_for_delay(24) == Path(
            f"data/raw/replay/beijing_2016_{name}_delay24h"
        )
        assert spec.minio_prefix_for_delay(72) == f"replay/beijing_2016_{name}_delay72h"

        start_ts = pd.Timestamp(spec.start_utc)
        end_ts = pd.Timestamp(spec.end_utc)
        if prev_end is not None:
            assert start_ts == prev_end
        prev_end = end_ts
        window_hours = int((end_ts - start_ts) / pd.Timedelta(hours=1))
        assert window_hours == hours
        total_hours += window_hours

    # Leap-year 2016 has 366 contiguous days = 8,784 hours.
    assert total_hours == 366 * 24 == 8784

    all_runs = expand_replay_window_runs(DEFAULT_WINDOW_CONFIG, window="all")
    assert len(all_runs) == 12
    assert [(spec.name, delay) for spec, delay in all_runs] == [
        (w, d) for w in ("q1", "q2", "q3", "q4") for d in (0, 24, 72)
    ]


def test_window_config_validation_rejects_mismatched_cutoff_and_unknown_window(tmp_path):
    bad_toml = tmp_path / "bad_windows.toml"
    bad_toml.write_text(
        "[windows.q1]\n"
        'start_utc = "2016-01-01T00:00:00Z"\n'
        'end_utc = "2016-04-01T00:00:00Z"\n'
        'common_eval_target_cutoff_utc = "2016-03-30T00:00:00Z"\n',
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="common_eval_target_cutoff_utc"):
        load_replay_window_configs(bad_toml)

    with pytest.raises(ValueError, match="Unknown replay window"):
        expand_replay_window_runs(DEFAULT_WINDOW_CONFIG, window="q5")


def test_cli_window_mode_runs_all_delays_with_cached_load_and_list_windows(tmp_path, capsys):
    listed = main(["--list-windows"])
    assert listed == []
    out = capsys.readouterr().out
    for key in ("q1:", "q2:", "q3:", "q4:"):
        assert key in out

    custom_cfg = tmp_path / "mini_windows.toml"
    out_tpl = str(tmp_path / "replay_{window}_delay{delay}h")
    custom_cfg.write_text(
        "[defaults]\n"
        'source = "beijing"\n'
        "delays_hours = [0, 24, 72]\n"
        f'output_dir_template = "{out_tpl}"\n\n'
        "[windows.q1]\n"
        'start_utc = "2016-01-01T00:00:00Z"\n'
        'end_utc = "2016-01-05T00:00:00Z"\n'
        'common_eval_target_cutoff_utc = "2016-01-02T00:00:00Z"\n',
        encoding="utf-8",
    )

    obs = _make_hourly_frame(start="2016-01-01T00:00:00Z", hours=100)
    with patch("ingest.replay_simulator.load_source_for_replay", return_value=obs) as mock_load:
        summaries = main(["--window-config", str(custom_cfg), "--window", "q1", "--all-delays"])
    # Observations for Q1 should only be fetched once across all 3 delay runs.
    assert mock_load.call_count == 1
    assert isinstance(summaries, list) and len(summaries) == 3
    assert [s.delay_hours for s in summaries] == [0, 24, 72]
    for d in (0, 24, 72):
        manifest_path = tmp_path / f"replay_q1_delay{d}h" / "replay_manifest.json"
        assert manifest_path.is_file()
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        assert manifest["delay_hours"] == d
        assert manifest["common_eval_target_cutoff_utc"] == "2016-01-02T00:00:00Z"

    with patch("ingest.replay_simulator.load_source_for_replay", return_value=obs):
        single = main(["--window-config", str(custom_cfg), "--window", "q1", "--delay-hours", "24"])
    assert isinstance(single, ReplaySummary)
    assert single.delay_hours == 24

    for invalid_argv in (
        ["--window", "q1", "--start", "2016-01-01T00:00:00Z"],
        ["--all-delays"],
        ["--window", "q1", "--all-delays", "--delay-hours", "24"],
        ["--window", "q1", "--output-dir", str(tmp_path / "fixed_dir")],
    ):
        with pytest.raises(SystemExit):
            main(invalid_argv)
