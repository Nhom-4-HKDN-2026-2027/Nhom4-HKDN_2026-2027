"""Integration tests for shared multi-city dbt staging and strict timezone checks."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import duckdb
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
DBT_DIR = REPO_ROOT / "dbt"


def _make_contract_parquet(
    path: Path,
    *,
    timestamps_utc: list[str],
    stations: tuple[str, ...] = ("st_1",),
) -> Path:
    rows = []
    for station_id in stations:
        for idx, ts in enumerate(timestamps_utc):
            rows.append(
                {
                    "station_id": station_id,
                    "event_time": pd.Timestamp(ts),
                    "pm25_ug_m3": 20.0 + idx,
                    "temperature_c": 24.5,
                    "relative_humidity_pct": 65.0,
                    "wind_speed_m_s": 2.1,
                    "wind_direction_deg": 180.0,
                    "precipitation_mm": 0.0,
                }
            )
    df = pd.DataFrame(rows)
    df["station_id"] = df["station_id"].astype("string")
    df["event_time"] = pd.to_datetime(df["event_time"], utc=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return path


def _run_dbt(
    tmp_path: Path,
    *dbt_args: str,
    vars_dict: dict | None = None,
) -> subprocess.CompletedProcess[str]:
    dbt_bin = Path(sys.executable).with_name("dbt")
    if not dbt_bin.exists():
        dbt_bin = Path(sys.executable).with_name("dbt.exe")

    db_path = tmp_path / "test_multi_city.duckdb"
    target_dir = tmp_path / "dbt_target"
    log_dir = tmp_path / "dbt_logs"
    env = {**os.environ, "DBT_DUCKDB_PATH": str(db_path)}

    cmd = [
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
    ]
    if vars_dict is not None:
        cmd.extend(["--vars", json.dumps(vars_dict)])

    return subprocess.run(
        cmd,
        cwd=str(DBT_DIR),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_shared_staging_replaces_city_specific_sql_files():
    staging_dir = DBT_DIR / "models" / "staging"
    assert (staging_dir / "stg_city_pm25_weather.sql").exists()
    assert not (staging_dir / "stg_beijing_pm25_weather.sql").exists()
    assert not (staging_dir / "stg_chiangmai_pm25_weather.sql").exists()


def test_chiangmai_runs_through_shared_staging_via_config_only(tmp_path: Path):
    parquet_path = _make_contract_parquet(
        tmp_path / "chiangmai.parquet",
        timestamps_utc=[
            # 2026-11-24 00:00..02:00 UTC -> 07:00..09:00 Asia/Bangkok (Loy Krathong, is_day_off=False)
            "2026-11-24T00:00:00Z",
            "2026-11-24T01:00:00Z",
            "2026-11-24T02:00:00Z",
            # 2026-12-04 17:00 UTC -> 2026-12-05 00:00 Asia/Bangkok (Father's Day, is_day_off=True)
            "2026-12-04T17:00:00Z",
        ],
        stations=("cm_101", "cm_102"),
    )

    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["ChiangMai"],
            "chiangmai_source_path": str(parquet_path),
            "export_features": False,
        },
    )
    assert res.returncode == 0, f"dbt build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    with duckdb.connect(str(tmp_path / "test_multi_city.duckdb"), read_only=True) as con:
        df = con.execute(
            "SELECT city, station_id, event_time, hour, is_holiday "
            "FROM pm25_hourly_features ORDER BY station_id, event_time"
        ).df()

    assert len(df) == 8
    assert set(df["city"].unique()) == {"ChiangMai"}
    # 2026-11-24T00:00:00Z in Asia/Bangkok (UTC+7) -> hour 7, Loy Krathong is_holiday=False
    first = df.iloc[0]
    assert int(first["hour"]) == 7
    assert bool(first["is_holiday"]) is False
    # 2026-12-04T17:00:00Z in Asia/Bangkok -> 2026-12-05 00:00 -> hour 0, Father's Day is_holiday=True
    fourth = df.iloc[3]
    assert int(fourth["hour"]) == 0
    assert bool(fourth["is_holiday"]) is True


def test_new_city_added_via_config_only_and_multi_city_build(tmp_path: Path):
    danang_path = _make_contract_parquet(
        tmp_path / "danang.parquet",
        timestamps_utc=[
            # 2026-09-01 17:00 UTC -> 2026-09-02 00:00 Asia/Ho_Chi_Minh (VN National Day, is_day_off=True)
            "2026-09-01T17:00:00Z",
            "2026-09-01T18:00:00Z",
        ],
        stations=("dn_01",),
    )

    # Add brand-new city 'Danang' alongside 'BeijingSample' purely via config vars (zero SQL files)
    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["BeijingSample", "Danang"],
            "city_sources": {
                "BeijingSample": {
                    "city": "Beijing",
                    "format": "csv",
                    "path": "../data/sample/beijing_multisite_features.csv",
                },
                "Danang": {
                    "format": "parquet",
                    "path": str(danang_path),
                    "timezone": "Asia/Ho_Chi_Minh",
                    "holiday_calendar": "vn",
                },
            },
            "export_features": False,
        },
    )
    assert res.returncode == 0, f"dbt build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    with duckdb.connect(str(tmp_path / "test_multi_city.duckdb"), read_only=True) as con:
        summary = dict(
            con.execute("SELECT city, COUNT(*) FROM pm25_hourly_features GROUP BY city").fetchall()
        )
        dn_rows = con.execute(
            "SELECT hour, is_holiday FROM pm25_hourly_features "
            "WHERE city = 'Danang' ORDER BY event_time"
        ).fetchall()

    assert set(summary.keys()) == {"Beijing", "Danang"}
    assert summary["Danang"] == 2
    assert summary["Beijing"] > 0
    assert dn_rows == [(0, True), (1, True)]


def test_missing_timezone_in_config_stops_dbt_build_with_clear_message(tmp_path: Path):
    parquet_path = _make_contract_parquet(
        tmp_path / "mystery.parquet",
        timestamps_utc=["2026-11-24T00:00:00Z", "2026-11-24T01:00:00Z"],
        stations=("mx_1",),
    )

    # Case 1: New city in city_sources without timezone in city_sources or city_timezones
    res_new = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["MysteryCity"],
            "city_sources": {
                "MysteryCity": {
                    "format": "parquet",
                    "path": str(parquet_path),
                }
            },
            "export_features": False,
        },
    )
    combined_new = f"{res_new.stdout}\n{res_new.stderr}"
    assert res_new.returncode != 0
    assert "Missing timezone configuration" in combined_new
    assert "MysteryCity" in combined_new

    # Case 2: Existing city (ChiangMai) when removed from city_timezones
    res_removed = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["ChiangMai"],
            "chiangmai_source_path": str(parquet_path),
            "city_timezones": {"Beijing": "Asia/Shanghai"},
            "export_features": False,
        },
    )
    combined_removed = f"{res_removed.stdout}\n{res_removed.stderr}"
    assert res_removed.returncode != 0
    assert "Missing timezone configuration" in combined_removed
    assert "ChiangMai" in combined_removed


def test_missing_timezone_in_runtime_data_stops_dbt_build_with_clear_message(tmp_path: Path):
    replay_path = _make_contract_parquet(
        tmp_path / "replay_unconfigured.parquet",
        timestamps_utc=["2026-11-24T00:00:00Z", "2026-11-24T01:00:00Z"],
        stations=("9999999",),
    )

    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "source_mode": "replay_parquet",
            "replay_batches_path": str(replay_path),
            "default_city": "UnconfiguredCity",
            "export_features": False,
        },
    )
    combined = f"{res.stdout}\n{res.stderr}"
    assert res.returncode != 0
    assert "Missing timezone configuration" in combined
    assert "UnconfiguredCity" in combined


def test_explicit_local_timezone_override_allows_unconfigured_city(tmp_path: Path):
    parquet_path = _make_contract_parquet(
        tmp_path / "tokyo.parquet",
        timestamps_utc=["2026-11-24T00:00:00Z", "2026-11-24T01:00:00Z"],
        stations=("tk_1",),
    )

    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["Tokyo"],
            "city_sources": {
                "Tokyo": {
                    "format": "parquet",
                    "path": str(parquet_path),
                }
            },
            "local_timezone": "Asia/Tokyo",
            "export_features": False,
        },
    )
    assert res.returncode == 0, f"dbt build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    with duckdb.connect(str(tmp_path / "test_multi_city.duckdb"), read_only=True) as con:
        rows = con.execute(
            "SELECT hour, is_holiday FROM pm25_hourly_features ORDER BY event_time"
        ).fetchall()

    # UTC+9 -> 00:00Z is 09:00 local, no Tokyo holiday table -> is_holiday=False
    assert rows == [(9, False), (10, False)]


def test_calendar_events_join_off_by_default(tmp_path: Path):
    parquet_path = _make_contract_parquet(
        tmp_path / "chiangmai_default.parquet",
        timestamps_utc=["2026-11-24T00:00:00Z", "2026-11-24T01:00:00Z"],
        stations=("cm_1",),
    )

    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["ChiangMai"],
            "chiangmai_source_path": str(parquet_path),
            "export_features": False,
        },
    )
    assert res.returncode == 0, f"dbt build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    with duckdb.connect(str(tmp_path / "test_multi_city.duckdb"), read_only=True) as con:
        cols = [r[0] for r in con.execute("DESCRIBE pm25_hourly_features").fetchall()]

    assert "calendar_is_holiday" not in cols
    assert "calendar_is_event" not in cols
    assert "calendar_event_type" not in cols
    assert "calendar_event_name" not in cols


def test_calendar_events_join_csv_adds_holiday_and_event_columns(tmp_path: Path):
    # Beijing (UTC+8):
    # - 2016-01-01T00:00:00Z -> 2016-01-01 08:00 local (holiday)
    # - 2016-01-04T00:00:00Z -> 2016-01-04 08:00 local (normal day, no match)
    # - 2016-01-05T00:00:00Z -> 2016-01-05 08:00 local (event)
    # - 2016-01-06T00:00:00Z -> 2016-01-06 08:00 local (weather_alert)
    bj_path = _make_contract_parquet(
        tmp_path / "beijing_2016_cal.parquet",
        timestamps_utc=[
            "2016-01-01T00:00:00Z",
            "2016-01-04T00:00:00Z",
            "2016-01-05T00:00:00Z",
            "2016-01-06T00:00:00Z",
        ],
        stations=("beijing_Aotizhongxin",),
    )

    cal_csv = tmp_path / "calendar_events_sample.csv"
    cal_csv.write_text(
        "date,city,type,name,source,source_url,fetched_at_utc\n"
        "2016-01-01,Beijing,holiday,Tết Dương lịch,seed:cn_holidays,,\n"
        "2016-01-05,Beijing,event,Beijing Marathon,rss:test,https://example.com/1,2016-01-05T01:00:00Z\n"
        "2016-01-06,Beijing,weather_alert,Heavy Smog Red Alert,rss:test,https://example.com/2,2016-01-06T01:00:00Z\n",
        encoding="utf-8",
    )

    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["Beijing"],
            "beijing_source_path": str(bj_path),
            "include_calendar_events": True,
            "calendar_events_path": str(cal_csv),
            "export_features": False,
        },
    )
    assert res.returncode == 0, f"dbt build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    with duckdb.connect(str(tmp_path / "test_multi_city.duckdb"), read_only=True) as con:
        rows = con.execute(
            "SELECT CAST(event_time AT TIME ZONE 'Asia/Shanghai' AS DATE) AS d, "
            "calendar_is_holiday, calendar_is_event, calendar_event_type, calendar_event_name "
            "FROM pm25_hourly_features ORDER BY event_time"
        ).fetchall()

    assert len(rows) == 4
    assert rows[0][1:] == (True, False, "holiday", "Tết Dương lịch")
    assert rows[1][1:] == (False, False, None, None)
    assert rows[2][1:] == (False, True, "event", "Beijing Marathon")
    assert rows[3][1:] == (False, True, "weather_alert", "Heavy Smog Red Alert")


def test_calendar_events_join_parquet_source(tmp_path: Path):
    cm_path = _make_contract_parquet(
        tmp_path / "chiangmai_cal.parquet",
        timestamps_utc=[
            # 2026-11-23T17:00:00Z -> 2026-11-24 00:00 Asia/Bangkok (event)
            "2026-11-23T17:00:00Z",
            "2026-11-24T17:00:00Z",
        ],
        stations=("cm_1",),
    )

    cal_parquet = tmp_path / "events.parquet"
    pd.DataFrame(
        [
            {
                "date": "2026-11-24",
                "city": "ChiangMai",
                "type": "event",
                "name": "Yi Peng Lantern Festival",
                "source": "rss:thailand",
                "source_url": "https://example.com/yipeng",
                "fetched_at_utc": "2026-11-24T00:00:00Z",
            }
        ]
    ).to_parquet(cal_parquet, index=False)

    res = _run_dbt(
        tmp_path,
        "build",
        "--full-refresh",
        vars_dict={
            "cities": ["ChiangMai"],
            "chiangmai_source_path": str(cm_path),
            "include_calendar_events": True,
            "calendar_events_path": str(cal_parquet),
            "export_features": False,
        },
    )
    assert res.returncode == 0, f"dbt build failed:\nSTDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"

    with duckdb.connect(str(tmp_path / "test_multi_city.duckdb"), read_only=True) as con:
        rows = con.execute(
            "SELECT calendar_is_holiday, calendar_is_event, calendar_event_type, calendar_event_name "
            "FROM pm25_hourly_features ORDER BY event_time"
        ).fetchall()

    assert rows == [
        (False, True, "event", "Yi Peng Lantern Festival"),
        (False, False, None, None),
    ]
