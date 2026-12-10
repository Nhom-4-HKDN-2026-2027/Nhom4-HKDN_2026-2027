"""Prepare training rows using only labels available at the replay clock."""

import numpy as np
import pandas as pd


def prepare_matured_training_data(features, labels, *, as_of):
    clock = pd.Timestamp(as_of)
    if pd.isna(clock) or clock.tzinfo is None:
        raise ValueError("as_of must be timezone-aware")
    clock = clock.tz_convert("UTC")

    feature_required = {"station_id", "event_time", "pm25_ug_m3"}
    label_required = {
        "station_id",
        "target_time",
        "actual_pm25_ug_m3",
        "label_available_at",
    }
    if not feature_required.issubset(features.columns):
        raise ValueError("Missing feature columns")
    if not label_required.issubset(labels.columns):
        raise ValueError("Missing label columns")

    frame = features.drop(
        columns=["target", "target_time", "actual", "label_available_at"],
        errors="ignore",
    ).copy()
    actuals = labels[list(label_required)].copy()

    for table in (frame, actuals):
        station = table["station_id"]
        if station.isna().any() or not station.map(lambda value: isinstance(value, str)).all():
            raise ValueError("Invalid station_id")
        table["station_id"] = station.str.strip()
        if table["station_id"].eq("").any():
            raise ValueError("Empty station_id")

    frame["event_time"] = pd.to_datetime(frame["event_time"], utc=True, errors="raise")
    actuals["target_time"] = pd.to_datetime(actuals["target_time"], utc=True, errors="raise")
    actuals["label_available_at"] = pd.to_datetime(
        actuals["label_available_at"], utc=True, errors="raise"
    )
    if (
        frame["event_time"].isna().any()
        or actuals[["target_time", "label_available_at"]].isna().any().any()
    ):
        raise ValueError("Missing timestamps")
    if (actuals["label_available_at"] < actuals["target_time"]).any():
        raise ValueError("Label arrives before target_time")

    frame = frame.loc[frame["event_time"] <= clock].copy()
    actuals = actuals.loc[actuals["label_available_at"] <= clock].copy()
    frame["target_time"] = frame["event_time"] + pd.Timedelta(hours=1)

    if frame.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Duplicate feature key")
    if actuals.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Duplicate label key")

    actuals["target"] = pd.to_numeric(actuals["actual_pm25_ug_m3"], errors="raise")
    actuals = actuals.loc[np.isfinite(actuals["target"].to_numpy(dtype=float))]

    result = frame.merge(
        actuals[["station_id", "target_time", "target", "label_available_at"]],
        on=["station_id", "target_time"],
        how="inner",
        validate="one_to_one",
    )
    current = pd.to_numeric(result["pm25_ug_m3"], errors="raise")
    result = result.loc[np.isfinite(current.to_numpy(dtype=float))].copy()

    return result.sort_values(["target_time", "station_id"]).reset_index(drop=True)
