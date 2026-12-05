"""Elec2 benchmark integration using the official MinIO input."""

import csv
import io
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd
from river import linear_model, optim, preprocessing

from ingest.notebook_inputs import read_input
from models.update_policies.adapters import (
    StreamSample,
    TrainerAdapter,
    to_training_example,
)

OBJECT_KEY = "notebook_inputs/elec2/electricity.csv"

FEATURES = (
    "date",
    "day",
    "period",
    "nswprice",
    "nswdemand",
    "vicprice",
    "vicdemand",
    "transfer",
)

EXPECTED_ROWS = 45312
TRAIN_END = 10000
CALIBRATION_END = 20000

LEARNING_RATES = (0.01, 0.05, 0.1)
L2 = 0.001

# Synthetic clock, not reconstructed historical timestamps.
CLOCK_START = datetime(2000, 1, 1, tzinfo=timezone.utc)
CLOCK_INTERVAL = timedelta(minutes=30)


def parse_elec2(content: bytes, expected_rows=EXPECTED_ROWS):
    header = next(csv.reader(io.StringIO(content.decode("utf-8"))))

    if len(header) != len(set(header)):
        raise ValueError("Duplicate CSV columns")

    df = pd.read_csv(
        io.BytesIO(content),
        encoding="utf-8",
        float_precision="round_trip",
    )

    required = set(FEATURES) | {"class"}

    if required - set(df.columns):
        raise ValueError("Missing required features")

    if set(df.columns) - required - {"ma_mau"}:
        raise ValueError("Unexpected columns")

    if len(df) != expected_rows:
        raise ValueError("Unexpected Elec2 row count")

    if df.isna().any().any():
        raise ValueError("Missing values")

    expected_ids = np.arange(1, len(df) + 1)

    if "ma_mau" not in df.columns:
        df.insert(0, "ma_mau", expected_ids)

    ids = pd.to_numeric(df["ma_mau"], errors="raise")

    if not np.array_equal(ids.to_numpy(), expected_ids):
        raise ValueError("Invalid source sample order")

    df["ma_mau"] = ids.astype("int64")

    for feature in FEATURES:
        values = pd.to_numeric(df[feature], errors="raise")

        if not np.isfinite(values).all():
            raise ValueError(f"Non-finite feature: {feature}")

        df[feature] = values.astype(float)

    day = df["day"]

    if not (day.between(1, 7) & (day % 1 == 0)).all():
        raise ValueError("Invalid day feature")

    df["day"] = day.astype("int64")

    labels = (
        df["class"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map(
            {
                "UP": True,
                "DOWN": False,
                "TRUE": True,
                "FALSE": False,
                "1": True,
                "0": False,
            }
        )
    )

    if labels.isna().any() or labels.nunique() != 2:
        raise ValueError("Invalid Elec2 labels")

    df["class"] = labels.astype(bool)

    return df[["ma_mau", *FEATURES, "class"]]


def to_stream(df):
    samples = []
    previous_label = None

    for index, row in enumerate(df.itertuples(index=False, name=None)):
        sample_id, *features, label = row

        timestamp = CLOCK_START + index * CLOCK_INTERVAL
        actual = float(label)

        samples.append(
            StreamSample(
                sample_id=str(sample_id),
                forecast_at=timestamp,
                label_available_at=timestamp,
                features=tuple(features),
                actual=actual,
                baseline=previous_label,
            )
        )

        previous_label = actual

    return tuple(samples)


def load_elec2():
    """Read verified source bytes directly through MinIO."""
    content = read_input(OBJECT_KEY)
    return to_stream(parse_elec2(content))


class Elec2Trainer(TrainerAdapter):
    dataset = "elec2"
    feature_schema = FEATURES

    def __init__(self, learning_rate):
        if learning_rate not in LEARNING_RATES:
            raise ValueError("Unsupported learning rate")
        self.learning_rate = learning_rate

    def fit(self, examples):
        if not examples:
            raise ValueError("Empty training window")

        model = preprocessing.StandardScaler() | linear_model.LogisticRegression(
            optimizer=optim.SGD(self.learning_rate),
            l2=L2,
        )

        for example in examples:
            features = dict(zip(FEATURES, example.features, strict=True))
            model.learn_one(features, bool(example.actual))

        return model

    def predict(self, estimator, features):
        predictions = []

        for values in features:
            prediction = estimator.predict_one(dict(zip(FEATURES, values, strict=True)))

            if prediction is None:
                raise ValueError("Missing classifier prediction")

            predictions.append(float(prediction))

        return tuple(predictions)


def select_learning_rate(samples):
    """Match Task 1 calibration without reading final labels."""
    train = samples[:TRAIN_END]
    calibration = samples[TRAIN_END:CALIBRATION_END]

    if len(train) != TRAIN_END:
        raise ValueError("Incomplete training period")

    if len(calibration) != CALIBRATION_END - TRAIN_END:
        raise ValueError("Incomplete calibration period")

    examples = tuple(
        to_training_example(
            sample,
            calibration[0].forecast_at,
        )
        for sample in train
    )

    features = tuple(s.features for s in calibration)
    actual = tuple(s.actual for s in calibration)

    scores = {}

    for rate in LEARNING_RATES:
        adapter = Elec2Trainer(rate)
        model = adapter.fit(examples)
        predicted = adapter.predict(model, features)

        scores[rate] = sum(p == y for p, y in zip(predicted, actual, strict=True)) / len(actual)

    # Preserve Task 1 candidate ordering when scores tie.
    selected = max(LEARNING_RATES, key=scores.__getitem__)

    return selected, scores


def with_label_delay(samples, delay_hours):
    """Construct a causal baseline on the existing synthetic half-hour clock."""
    if type(delay_hours) is not int or delay_hours not in (0, 24, 72):
        raise ValueError("Unsupported Elec2 label delay")
    samples = tuple(samples)
    delay = timedelta(hours=delay_hours)
    lag = max(1, delay // CLOCK_INTERVAL)
    for i, sample in enumerate(samples):
        if sample.label_available_at != sample.forecast_at:
            raise ValueError("Expected immediate-label source")
        if i and sample.forecast_at - samples[i - 1].forecast_at != CLOCK_INTERVAL:
            raise ValueError("Non-contiguous Elec2 clock")
    return tuple(
        replace(
            sample,
            label_available_at=sample.forecast_at + delay,
            baseline=samples[i - lag].actual if i >= lag else None,
        )
        for i, sample in enumerate(samples)
    )
