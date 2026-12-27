"""Beijing benchmark preparation based on the baseline notebook."""

import hashlib
import json
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from ingest.feature_contract import normalize_feature_table
from ingest.sources import load_observations
from models.update_policies.acceptance import BEIJING_FEATURES
from models.update_policies.adapters import (
    StreamSample,
    TrainerAdapter,
    require_aware,
)

TIMEZONE = "Asia/Shanghai"
FEATURE_SCHEMA_VERSION = "pm25-13-v2-int64-calendar"

SEED = 42

TRAIN_START = pd.Timestamp("2013-01-01", tz=TIMEZONE)
TRAIN_END = pd.Timestamp("2016-01-01", tz=TIMEZONE)
TEST_START = TRAIN_END
TEST_END = pd.Timestamp("2017-01-01", tz=TIMEZONE)

SOURCE_CONFIG = Path(__file__).resolve().parents[2] / "ingest" / "sources.toml"


def load_beijing():
    """Read checksummed observations using the official adapter."""
    frame = load_observations(
        "beijing",
        SOURCE_CONFIG,
    )

    frame = normalize_feature_table(frame)

    if len(frame) != 420768:
        raise ValueError("Unexpected historical observation count")

    if frame.station_id.nunique() != 12:
        raise ValueError("Unexpected station count")

    return frame


def prepare_features(frame):
    """Match baseline feature engineering, with continuity checks."""
    data = normalize_feature_table(frame)

    intervals = data.groupby("station_id")["event_time"].diff()

    if not intervals.dropna().eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Non-contiguous hourly observations")

    grouped = data.groupby("station_id")["pm25_ug_m3"]

    data["target"] = grouped.shift(-1)
    data["target_time"] = data["event_time"] + pd.Timedelta(hours=1)

    for lag in (1, 3, 24):
        data[f"pm25_lag_{lag}h"] = grouped.shift(lag)

    local_time = data["event_time"].dt.tz_convert(TIMEZONE)

    data["hour"] = local_time.dt.hour.astype("int64")
    data["weekday"] = local_time.dt.dayofweek.astype("int64")
    data["month"] = local_time.dt.month.astype("int64")

    data = data.dropna(subset=["pm25_ug_m3", "target"]).copy()

    missing_features = set(BEIJING_FEATURES) - set(data.columns)

    if missing_features:
        raise ValueError(f"Missing model features: {sorted(missing_features)}")

    if not np.isfinite(data[["pm25_ug_m3", "target"]].to_numpy()).all():
        raise ValueError("Non-finite current PM2.5 or target")

    if (data[["pm25_ug_m3", "target"]] < 0).any().any():
        raise ValueError("Negative PM2.5 requires source review")

    if data.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Duplicate prediction identity")

    return data.sort_values(["target_time", "station_id"]).reset_index(drop=True)


def split_baseline_periods(data):
    """Use the chronological target-time split from main."""
    target = data["target_time"]

    train = data.loc[(target >= TRAIN_START) & (target < TRAIN_END)].copy()

    test = data.loc[(target >= TEST_START) & (target < TEST_END)].copy()

    if train.empty or test.empty:
        raise ValueError("Empty training or test period")

    if train.target_time.max() >= test.target_time.min():
        raise ValueError("Training and test overlap")

    return train, test


def persistence_metrics(frame):
    """Forecast the next hour with current PM2.5."""
    if frame.empty:
        raise ValueError("Empty evaluation population")

    actual = frame["target"].to_numpy(dtype=float)
    predicted = frame["pm25_ug_m3"].to_numpy(dtype=float)

    error = actual - predicted

    if not np.isfinite(error).all():
        raise ValueError("Non-finite persistence error")

    return {
        "samples": len(frame),
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
    }


def population_fingerprint(frame):
    """Hash ordered station/target identities for comparison."""
    identities = [
        [str(station), timestamp.isoformat()]
        for station, timestamp in zip(
            frame["station_id"],
            frame["target_time"],
            strict=True,
        )
    ]

    return hashlib.sha256(json.dumps(identities).encode()).hexdigest()


def to_beijing_stream(frame, *, label_delay_hours=0):
    """Convert prepared rows into chronological replay samples."""
    if type(label_delay_hours) is not int or label_delay_hours not in (0, 24, 72):
        raise ValueError("Unsupported Beijing label delay")
    required = set(BEIJING_FEATURES) | {
        "event_time",
        "target_time",
        "target",
    }

    if required - set(frame.columns):
        raise ValueError("Incomplete prepared Beijing data")

    if frame.empty:
        raise ValueError("Empty Beijing stream")

    if frame.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Duplicate Beijing sample identity")

    ordered = frame.sort_values(["target_time", "station_id"])

    samples = []

    for row in ordered.to_dict("records"):
        forecast_at = pd.Timestamp(row["event_time"]).to_pydatetime()

        target_at = pd.Timestamp(row["target_time"]).to_pydatetime()

        require_aware(forecast_at)
        require_aware(target_at)

        if target_at - forecast_at != timedelta(hours=1):
            raise ValueError("Invalid Beijing forecast horizon")

        station = row["station_id"]

        # Internal research identity, not a production event schema.
        sample_id = json.dumps(
            [station, pd.Timestamp(target_at).isoformat()],
            ensure_ascii=False,
            separators=(",", ":"),
        )

        samples.append(
            StreamSample(
                sample_id=sample_id,
                forecast_at=forecast_at,
                label_available_at=target_at + timedelta(hours=label_delay_hours),
                features=tuple(row[name] for name in BEIJING_FEATURES),
                actual=float(row["target"]),
                baseline=float(row["pm25_ug_m3"]),
            )
        )

    return tuple(samples)


class BeijingTrainer(TrainerAdapter):
    """Connect research replay to the official PM2.5 trainer."""

    dataset = "beijing"
    feature_schema = BEIJING_FEATURES
    requires_validation = True

    def fit(self, examples):
        raise ValueError("Beijing training requires explicit validation")

    @staticmethod
    def _to_frame(examples, decision_at):
        require_aware(decision_at)

        rows = []

        for sample in examples:
            if sample.label_available_at > decision_at:
                raise ValueError("Future label in trainer input")

            target_at = sample.forecast_at + timedelta(hours=1)
            delay = sample.label_available_at - target_at

            if delay not in tuple(timedelta(hours=h) for h in (0, 24, 72)):
                raise ValueError("Invalid Beijing label delay")

            row = dict(
                zip(
                    BEIJING_FEATURES,
                    sample.features,
                    strict=True,
                )
            )

            row["event_time"] = sample.forecast_at
            row["target_time"] = target_at
            row["target"] = sample.actual

            rows.append(row)

        return pd.DataFrame(rows)

    @staticmethod
    def _population(frame):
        return {
            (
                str(station),
                pd.Timestamp(target).isoformat(),
            )
            for station, target in zip(
                frame["station_id"],
                frame["target_time"],
                strict=True,
            )
        }

    def fit_with_validation(
        self,
        training,
        validation,
        *,
        decision_at,
        training_window_days,
        validation_window_days,
        min_training_samples,
    ):
        from models.train import FEATURES, train_model

        self.last_fit_cpu_seconds = None
        if tuple(FEATURES) != self.feature_schema:
            raise ValueError("Official trainer schema mismatch")

        require_aware(decision_at)

        now = pd.Timestamp(decision_at).tz_convert("UTC")

        if now.floor("h") != now:
            raise ValueError("Beijing decision time must align with hourly data")

        if type(validation_window_days) is not int or validation_window_days <= 0:
            raise ValueError("validation_window_days must be a positive integer")

        if len(training) < min_training_samples or not validation:
            raise ValueError("Insufficient trainer populations")

        train_ids = {s.sample_id for s in training}
        val_ids = {s.sample_id for s in validation}

        if (
            len(train_ids) != len(training)
            or len(val_ids) != len(validation)
            or train_ids & val_ids
        ):
            raise ValueError("Invalid trainer population identities")

        train_frame = self._to_frame(training, decision_at)
        val_frame = self._to_frame(validation, decision_at)

        training_population = self._population(train_frame)
        validation_population = self._population(val_frame)

        if (
            len(training_population) != len(training)
            or len(validation_population) != len(validation)
            or training_population & validation_population
        ):
            raise ValueError("Invalid station-target population")

        # Convert right-closed replay windows into the
        # official trainer's half-open hourly windows.
        delays = {
            sample.label_available_at - sample.forecast_at - timedelta(hours=1)
            for sample in (*training, *validation)
        }

        if len(delays) != 1:
            raise ValueError("Mixed Beijing label delays")

        delay = next(iter(delays))

        validation_end = now - delay + pd.Timedelta(hours=1)

        validation_start = validation_end - pd.Timedelta(days=validation_window_days)

        training_start = validation_start - pd.Timedelta(days=training_window_days)

        if not (
            train_frame["target_time"].ge(training_start)
            & train_frame["target_time"].lt(validation_start)
        ).all():
            raise ValueError("Training window mismatch")

        if not (
            val_frame["target_time"].ge(validation_start)
            & val_frame["target_time"].lt(validation_end)
        ).all():
            raise ValueError("Validation window mismatch")

        # Supply only the samples already admitted by replay.
        # Never fill omitted champion-training validation samples.
        data = pd.concat(
            [train_frame, val_frame],
            ignore_index=True,
        )

        config = {
            "validation_start": validation_start.isoformat(),
            "validation_end": validation_end.isoformat(),
            "training_window_days": training_window_days,
            "min_train_samples": min_training_samples,
            "model_params": {
                "random_state": SEED,
            },
            "publish": False,
        }

        result = train_model(data, config)
        self.last_fit_cpu_seconds = result["metrics"]["train_cpu_seconds"]

        if result["train_samples"] != len(training):
            raise ValueError("Official trainer changed training population")

        if result["validation_samples"] != len(validation):
            raise ValueError("Official trainer changed validation population")

        if self._population(result["evaluation"]) != validation_population:
            raise ValueError("Official trainer validation identity mismatch")

        if result["run_id"] is not None or result["model_uri"] is not None:
            raise RuntimeError("Unexpected trainer publication")

        model = result["model"]

        expected_mapping = {
            name: index for index, name in enumerate(sorted(train_frame["station_id"].unique()))
        }

        if model.station_mapping != expected_mapping:
            raise ValueError("Trainer station mapping mismatch")

        return model

    def predict(self, estimator, features):
        if not features:
            return ()

        frame = pd.DataFrame(
            features,
            columns=self.feature_schema,
        )

        predictions = estimator.predict(None, frame)

        return tuple(float(value) for value in predictions)


def to_shared_beijing_stream(
    features: pd.DataFrame,
    labels: pd.DataFrame,
    *,
    label_delay_hours: int,
) -> tuple[StreamSample, ...]:
    """Join official feature rows with the upstream delayed-label schedule.

    This offline research adapter does not generate labels, publish models,
    or modify the source feature table. Missing current or target PM2.5
    values are excluded from the supervised replay population.
    """
    if type(label_delay_hours) is not int or label_delay_hours not in (0, 24, 72):
        raise ValueError("Unsupported Beijing label delay")

    feature_columns = list(BEIJING_FEATURES) + ["event_time"]
    label_columns = [
        "station_id",
        "target_time",
        "actual_pm25_ug_m3",
        "label_available_at",
        "delay_hours",
    ]

    if set(feature_columns) - set(features.columns):
        raise ValueError("Incomplete official feature table")

    if set(label_columns) - set(labels.columns):
        raise ValueError("Incomplete official label schedule")

    if "city" in features.columns and not features["city"].eq("Beijing").all():
        raise ValueError("Expected Beijing feature rows only")

    data = features[feature_columns].copy()
    schedule = labels[label_columns].copy()

    for frame, columns in (
        (data, ("event_time",)),
        (schedule, ("target_time", "label_available_at")),
    ):
        for column in columns:
            timestamps = pd.to_datetime(frame[column], errors="raise")
            if timestamps.dt.tz is None or timestamps.isna().any():
                raise ValueError("Expected timezone-aware timestamps")

            timestamps = timestamps.dt.tz_convert("UTC")

            if not timestamps.eq(timestamps.dt.floor("h")).all():
                raise ValueError("Expected hourly timestamps")

            frame[column] = timestamps

    for frame in (data, schedule):
        stations = frame["station_id"]

        if stations.isna().any() or stations.astype(str).str.strip().eq("").any():
            raise ValueError("Invalid station identity")

    if data.duplicated(["station_id", "event_time"]).any():
        raise ValueError("Duplicate feature identity")

    if schedule.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Duplicate label identity")

    if not schedule["delay_hours"].eq(label_delay_hours).all():
        raise ValueError("Label delay mismatch")

    expected_delay = pd.Timedelta(hours=label_delay_hours)

    if not (schedule["label_available_at"] - schedule["target_time"]).eq(expected_delay).all():
        raise ValueError("Label availability mismatch")

    data["target_time"] = data["event_time"] + pd.Timedelta(hours=1)

    joined = data.merge(
        schedule,
        on=["station_id", "target_time"],
        how="inner",
        validate="one_to_one",
    )

    joined = joined.dropna(subset=["pm25_ug_m3", "actual_pm25_ug_m3"]).copy()

    if joined.empty:
        raise ValueError("Empty shared supervised population")

    joined["target"] = joined["actual_pm25_ug_m3"]

    values = joined[["pm25_ug_m3", "target"]].to_numpy(dtype=float)

    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("Invalid supervised PM2.5 values")

    joined = joined.sort_values(["target_time", "station_id"]).reset_index(drop=True)

    samples = to_beijing_stream(
        joined,
        label_delay_hours=label_delay_hours,
    )

    for sample, expected in zip(
        samples,
        joined["label_available_at"],
        strict=True,
    ):
        if pd.Timestamp(sample.label_available_at) != expected:
            raise ValueError("Stream availability differs from upstream schedule")

    return samples
