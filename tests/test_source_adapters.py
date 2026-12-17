import json
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import pandas as pd
import pytest

from ingest.feature_contract import FEATURE_COLUMNS
from ingest.sources import load_observations

CONFIG = Path("ingest/sources.toml")
SAMPLE = Path("data/sample")


def test_vietnam_offline_and_adjacent_windows():
    full = load_observations("vietnam_sample", CONFIG)
    assert list(full) == FEATURE_COLUMNS
    assert len(full) == 815 and not full.isna().any().any()
    assert str(full.station_id.dtype) == "string" and str(full.event_time.dt.tz) == "UTC"
    assert set(full.dtypes.iloc[2:].astype(str)) == {"float64"}
    a, b, c = [f"2025-11-{day}T00:00:00Z" for day in (15, 16, 17)]
    left = load_observations("vietnam_sample", CONFIG, start_utc=a, end_utc=b)
    right = load_observations("vietnam_sample", CONFIG, start_utc=b, end_utc=c)
    assert left.event_time.max() < pd.Timestamp(b) == right.event_time.min()
    assert len(left) + len(right) == full.event_time.lt(c).sum()


@pytest.mark.parametrize(
    "start,end",
    [
        ("2025-11-15T06:00+05:30", "2025-11-16T00:00Z"),
        ("2025-11-15", "2025-11-16T00:00Z"),
        (None, "2025-11-15T00:00Z"),
        ("2025-11-15T00:01Z", "2025-11-15T01:00Z"),
        ("2025-11-16T00:00Z", "2025-11-15T00:00Z"),
    ],
)
def test_bad_windows(start, end):
    with pytest.raises(ValueError, match="Window bounds|both start_utc|strictly greater"):
        load_observations("vietnam_sample", CONFIG, start_utc=start, end_utc=end)


@pytest.fixture
def plugin(tmp_path, monkeypatch):
    import ingest.adapters

    monkeypatch.setattr(ingest.adapters, "__path__", [str(tmp_path), *ingest.adapters.__path__])
    (tmp_path / "third_source.py").write_text(
        "import pandas as pd\ndef read_observations(settings, *, start_utc, end_utc):\n"
        "    return pd.read_csv(settings['csv'])\n"
    )
    data = tmp_path / "observations.csv"
    config = tmp_path / "sources.toml"
    config.write_text(f'[sources.test]\nadapter="third_source"\ncsv="{data}"\n')
    frame = pd.DataFrame({col: [1.0] * 10 for col in FEATURE_COLUMNS[2:]})
    frame["station_id"] = "A"
    frame["event_time"] = pd.date_range("2020-01-01", periods=10, freq="h", tz="UTC")

    def run(frame):
        frame.to_csv(data, index=False)
        return load_observations("test", config)

    return frame, run


@pytest.mark.parametrize("missing", [5, 6, 7])
def test_missing_threshold(plugin, missing, caplog):
    frame, run = plugin
    for idx in range(missing):
        frame.loc[idx, FEATURE_COLUMNS[2 + (idx % 2)]] = float("nan")
    if missing <= 6:
        assert run(frame).isna().sum().sum() == missing
    else:
        with pytest.raises(ValueError, match="7/60"):
            run(frame)
        assert "data_quality_alert" in caplog.text and "source=test" in caplog.text


@pytest.mark.parametrize("missing", [5, 6])
def test_per_column_missing_threshold(plugin, missing, caplog):
    frame, run = plugin
    frame.loc[: missing - 1, "precipitation_mm"] = float("nan")
    if missing <= 5:
        assert run(frame).precipitation_mm.isna().sum() == missing
    else:
        with pytest.raises(ValueError, match="precipitation_mm missing 6/10 rows exceed 50%"):
            run(frame)
        assert "data_quality_alert" in caplog.text and "source=test" in caplog.text


@pytest.mark.parametrize(
    "column,bad",
    [
        ("station_id", None),
        ("event_time", "2020-01-01"),
        ("event_time", "2020-01-01T01:01Z"),
        ("pm25_ug_m3", -0.01),
        ("wind_speed_m_s", -1),
        ("precipitation_mm", -1),
        ("relative_humidity_pct", 100.1),
        ("relative_humidity_pct", -1),
        ("wind_direction_deg", 361),
        ("wind_direction_deg", -1),
        ("temperature_c", float("inf")),
        ("temperature_c", "hot"),
    ],
)
def test_invalid_values_alert(plugin, column, bad, caplog):
    frame, run = plugin
    frame[column] = frame[column].astype(object)
    frame.loc[0, column] = bad
    with pytest.raises(ValueError):
        run(frame)
    assert "data_quality_alert" in caplog.text and "source=test" in caplog.text


def test_extremes_and_empty(plugin, caplog):
    frame, run = plugin
    frame.loc[0, ["pm25_ug_m3", "temperature_c", "relative_humidity_pct", "wind_direction_deg"]] = [
        900,
        -40,
        100,
        360,
    ]
    assert run(frame).pm25_ug_m3.max() == 900
    with pytest.raises(ValueError, match="empty"):
        run(frame.iloc[:0])
    with pytest.raises(ValueError, match="temperature_c"):
        run(frame.drop(columns="temperature_c"))
    assert caplog.text.count("data_quality_alert") == 2


@pytest.mark.parametrize("problem", ["missing", "negative", "duplicate", "no_weather"])
def test_backfill_scopes_stations_before_preserving_invalid_rows(
    tmp_path, monkeypatch, problem, caplog
):
    from ingest.adapters import openaq

    start = pd.Timestamp("2025-01-01", tz="UTC")
    times = pd.date_range(start, periods=24, freq="h")
    pm = pd.DataFrame(
        {
            "station_id": 1,
            "city": "Hanoi",
            "station_name": "City",
            "event_time": times,
            "pm25_ug_m3": 20.0,
        }
    )
    wx = pm[["station_id", "event_time"]].copy()
    for col in FEATURE_COLUMNS[3:]:
        wx[col] = 1.0
    if problem == "missing":
        pm.loc[5, "pm25_ug_m3"] = float("nan")
    if problem == "negative":
        pm.loc[5, "pm25_ug_m3"] = -1
    if problem == "duplicate":
        pm = pd.concat([pm, pm.iloc[[5]]])
    if problem == "no_weather":
        wx = wx.drop(index=5)
    pm = pd.concat([pm, pm.iloc[[0]].assign(station_id=2)])
    monkeypatch.setattr(openaq, "load_or_fetch_vn_datasets", lambda **kwargs: (None, pm, wx))
    pipeline = tmp_path / "pipeline.toml"
    pipeline.write_text(
        '[pipeline]\nwindow_start_utc="2025-01-01T00:00Z"\nwindow_end_utc="2025-01-02T00:00Z"\nalive_cutoff_utc="2025-01-01T12:00Z"\nsample_start_utc="2025-01-01T00:00Z"\nsample_end_utc="2025-01-02T00:00Z"\n'
    )
    config = tmp_path / "sources.toml"
    config.write_text(f'[sources.vn]\nadapter="openaq"\npipeline_config="{pipeline}"\n')
    bounds = dict(start_utc=start.isoformat(), end_utc=times[10].isoformat())
    if problem in {"negative", "duplicate"}:
        with pytest.raises(ValueError, match="pm25_ug_m3|Duplicate"):
            load_observations("vn", config, **bounds)
        assert "data_quality_alert" in caplog.text and "2025-01-01" in caplog.text
    else:
        result = load_observations("vn", config, **bounds)
        assert len(result) == 10 and result.station_id.unique().tolist() == ["1"]
        assert result.isna().sum().sum() == (1 if problem == "missing" else 5)


@pytest.mark.parametrize("duplicate", [False, True])
def test_beijing_manifest_and_partition_keys(monkeypatch, duplicate, caplog):
    from ingest.adapters import beijing

    sample = pd.read_csv(SAMPLE / "beijing_multisite_features.csv")
    first, second = sample.iloc[:1000], sample.iloc[1000:]
    if duplicate:
        second = pd.concat([second, first.iloc[[0]]])
    prefix = "beijing_pm25/"
    objects, checksums = {}, {}
    for name, frame in [("part-a.parquet", first), ("part-b.parquet", second)]:
        payload = frame.to_parquet(index=False)
        objects[prefix + name] = payload
        checksums[name] = sha256(payload).hexdigest()
    objects[prefix + "manifest.json"] = json.dumps({"sha256_checksum": checksums}).encode()

    class Store:
        def get_object(self, *, Bucket, Key):
            assert Bucket == "raw"
            return {"Body": BytesIO(objects[Key])}

    monkeypatch.setattr(beijing, "create_client", Store)
    if duplicate:
        with pytest.raises(ValueError, match="Duplicate"):
            load_observations("beijing", CONFIG)
        assert "data_quality_alert" in caplog.text
    else:
        result = load_observations("beijing", CONFIG)
        assert list(result) == FEATURE_COLUMNS and len(result) == 2016
        assert result.isna().sum().sum() == 40


def test_configuration_errors(tmp_path):
    with pytest.raises(ValueError, match="unknown"):
        load_observations("absent", CONFIG)
    config = tmp_path / "sources.toml"
    config.write_text('name = "no-sources-table"\n')
    with pytest.raises(ValueError, match="sources"):
        load_observations("bad", config)
    config.write_text('[sources.bad]\nadapter="vietnam"\n')
    with pytest.raises(ValueError, match="pipeline_config"):
        load_observations("bad", config)
    config.write_text('[sources.bad]\nadapter="outside.module"\n')
    with pytest.raises(ValueError, match="adapter"):
        load_observations("bad", config)


def test_window_uses_whole_utc_hours():
    start = "2025-11-15T05:30:00+05:30"
    stop = "2025-11-15T06:30:00+05:30"
    batch = load_observations("vietnam_sample", CONFIG, start_utc=start, end_utc=stop)
    assert set(batch.event_time) == {pd.Timestamp("2025-11-15T00:00Z")}


def test_window_checks_hour_alignment_only_for_selected_rows(tmp_path):
    pm = pd.read_csv(SAMPLE / "openaq_pm25_hanoi_hcmc.csv")
    pm.loc[0, "event_time"] = "2025-11-15T00:05Z"
    source = tmp_path / "pm.csv"
    pm.to_csv(source, index=False)
    config = tmp_path / "sources.toml"
    config.write_text(
        f'[sources.sample]\nadapter="vietnam"\npm25_csv="{source}"\n'
        'weather_csv="data/sample/openmeteo_weather_hanoi_hcmc.csv"\n'
    )
    batch = load_observations(
        "sample", config, start_utc="2025-11-16T00:00Z", end_utc="2025-11-17T00:00Z"
    )
    assert (batch.event_time.dt.day == 16).all()
    with pytest.raises(ValueError, match="whole hours"):
        load_observations(
            "sample", config, start_utc="2025-11-15T00:00Z", end_utc="2025-11-16T00:00Z"
        )


def test_chiangmai_source_uses_cities_from_sources_toml(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import ingest.fetch_openaq as aq
    import ingest.verify_vietnam_data as pipeline
    from ingest.adapters import openaq

    (tmp_path / "ingest").mkdir()
    (tmp_path / "ingest" / "vietnam_pipeline.toml").write_text(
        '[pipeline]\nwindow_start_utc="2025-01-01T00:00:00Z"\n'
        'window_end_utc="2025-01-02T00:00:00Z"\n'
        'alive_cutoff_utc="2025-01-01T12:00:00Z"\n'
        'sample_start_utc="2025-01-01T00:00:00Z"\n'
        'sample_end_utc="2025-01-02T00:00:00Z"\n'
    )
    monkeypatch.setattr(openaq, "PROJECT_ROOT", tmp_path)
    monkeypatch.setenv("OPENAQ_API_KEY", "dummy")

    times = pd.date_range("2025-01-01T00:00:00Z", periods=24, freq="h")
    hourly_results = [
        {
            "value": 18.5,
            "period": {"datetimeFrom": {"utc": t.strftime("%Y-%m-%dT%H:%M:%SZ")}},
            "parameter": {"id": 2, "units": "µg/m³"},
            "coverage": {"percentComplete": 100},
        }
        for t in times
    ]
    locations_resp = Mock()
    locations_resp.json.return_value = {
        "results": [
            {
                "id": 101,
                "name": "Hanoi Station",
                "locality": "Hanoi",
                "coordinates": {"latitude": 21.03, "longitude": 105.85},
                "sensors": [{"id": 1001, "parameter": {"id": 2, "name": "pm25"}}],
            },
            {
                "id": 102,
                "name": "Bangkok Station",
                "locality": "Bangkok",
                "coordinates": {"latitude": 13.75, "longitude": 100.50},
                "sensors": [{"id": 1002, "parameter": {"id": 2, "name": "pm25"}}],
            },
            {
                "id": 103,
                "name": "Chiang Mai Station",
                "locality": "Chiang Mai",
                "coordinates": {"latitude": 18.79, "longitude": 98.99},
                "sensors": [{"id": 1003, "parameter": {"id": 2, "name": "pm25"}}],
            },
        ]
    }
    hourly_resp = Mock()
    hourly_resp.json.return_value = {"results": hourly_results}

    def fake_get(*, url, params, **kwargs):
        if url.endswith("/locations"):
            assert params["iso"] == "TH"
            return locations_resp
        return hourly_resp

    monkeypatch.setattr(aq, "_get_with_retry", fake_get)
    weather = pd.DataFrame(
        {
            "city": "ChiangMai",
            "station_id": 103,
            "station_name": "Chiang Mai Station",
            "latitude": 18.79,
            "longitude": 98.99,
            "event_time": times.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "temperature_c": 24.0,
            "relative_humidity_pct": 80.0,
            "wind_speed_m_s": 2.5,
            "wind_direction_deg": 90.0,
            "precipitation_mm": 0.0,
        }
    )
    monkeypatch.setattr(pipeline, "fetch_usable_stations_weather_2yr", Mock(return_value=weather))

    batch = load_observations("chiangmai", CONFIG)
    assert list(batch) == FEATURE_COLUMNS
    assert len(batch) == 24
    assert batch["station_id"].unique().tolist() == ["103"]
    assert (tmp_path / "data" / "raw" / "chiangmai" / "fetch_manifest.json").is_file()


def test_invalid_city_bbox_rejected(tmp_path, monkeypatch, caplog):
    import ingest.verify_vietnam_data as pipeline

    monkeypatch.setenv("OPENAQ_API_KEY", "dummy")
    monkeypatch.setattr(pipeline, "RAW_DIR", tmp_path / "raw")
    pipeline_cfg = tmp_path / "vietnam.toml"
    pipeline_cfg.write_text(f'[pipeline]\nraw_dir="{tmp_path / "raw"}"\n')
    config = tmp_path / "sources.toml"
    config.write_text(
        f'[sources.badcity]\nadapter="vietnam"\npipeline_config="{pipeline_cfg}"\n'
        "[sources.badcity.cities]\nBroken = [108.4, 15.9, 107.8, 16.3]\n"
    )
    with pytest.raises(ValueError, match="min_lon < max_lon"):
        load_observations("badcity", config)
    assert "data_quality_alert source=badcity" in caplog.text


@pytest.mark.parametrize("checksums", [None, []])
def test_malformed_beijing_manifest_alerts(monkeypatch, caplog, checksums):
    from ingest.adapters import beijing

    class Store:
        def get_object(self, **kwargs):
            return {"Body": BytesIO(json.dumps({"sha256_checksum": checksums}).encode())}

    monkeypatch.setattr(beijing, "create_client", Store)
    with pytest.raises(ValueError, match="sha256_checksum"):
        load_observations("beijing", CONFIG)
    assert "data_quality_alert source=beijing" in caplog.text


def test_vietnam_adapter_alias_matches_openaq(tmp_path):
    from ingest.adapters import openaq, vietnam

    assert vietnam.read_observations is openaq.read_observations

    config = tmp_path / "sources.toml"
    config.write_text(
        "[sources.openaq_sample]\n"
        'adapter = "openaq"\n'
        'pm25_csv = "data/sample/openaq_pm25_hanoi_hcmc.csv"\n'
        'weather_csv = "data/sample/openmeteo_weather_hanoi_hcmc.csv"\n\n'
        "[sources.vietnam_alias_sample]\n"
        'adapter = "vietnam"\n'
        'pm25_csv = "data/sample/openaq_pm25_hanoi_hcmc.csv"\n'
        'weather_csv = "data/sample/openmeteo_weather_hanoi_hcmc.csv"\n'
    )
    openaq_frame = load_observations("openaq_sample", config)
    alias_frame = load_observations("vietnam_alias_sample", config)
    pd.testing.assert_frame_equal(openaq_frame, alias_frame)
