"""Read OpenAQ PM2.5 observations and join weather for the same station and hour."""

from pathlib import Path

import pandas as pd

from ingest.feature_contract import build_vietnam_features, select_window
from ingest.fetch_openaq import compute_completeness_and_gaps
from ingest.pipeline_config import PROJECT_ROOT, load_config
from ingest.verify_vietnam_data import load_or_fetch_vn_datasets, select_usable_station_ids


def read_observations(settings, *, start_utc, end_utc) -> pd.DataFrame:
    if "pm25_csv" in settings or "weather_csv" in settings:
        pm, weather = (
            pd.read_csv(PROJECT_ROOT / settings[name], dtype={"station_id": "string"})
            for name in ("pm25_csv", "weather_csv")
        )
    else:
        config = load_config(PROJECT_ROOT / settings["pipeline_config"])
        raw_dir_setting = settings.get("raw_dir")
        raw_dir = (
            (
                Path(raw_dir_setting)
                if Path(raw_dir_setting).is_absolute()
                else PROJECT_ROOT / raw_dir_setting
            )
            if raw_dir_setting
            else config.path("raw_dir")
        )
        fetch_kwargs = {}
        if "cities" in settings:
            fetch_kwargs["city_bboxes"] = settings["cities"]
        if "country_iso" in settings:
            fetch_kwargs["country_iso"] = settings["country_iso"]
        _, pm, weather = load_or_fetch_vn_datasets(
            raw_dir=raw_dir,
            config=config,
            **fetch_kwargs,
        )
        completeness, _ = compute_completeness_and_gaps(pm, **config.metrics_kwargs())
        stations = select_usable_station_ids(completeness)
        pm = pm.loc[pm.station_id.isin(stations)]
        weather = weather.loc[weather.station_id.isin(stations)]
    return build_vietnam_features(
        select_window(pm, start_utc, end_utc), select_window(weather, start_utc, end_utc)
    )
