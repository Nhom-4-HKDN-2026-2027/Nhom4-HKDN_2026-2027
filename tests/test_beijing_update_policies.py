from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from models.update_policies.beijing import (
    persistence_metrics,
    prepare_features,
)


def test_quarterly_initial_fit_excludes_boundary_target_from_real_sample():
    from models.update_policies.acceptance import BEIJING_FEATURES
    from models.update_policies.adapters import TrainerAdapter
    from models.update_policies.beijing import to_beijing_stream
    from models.update_policies.policies import NoUpdatePolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    raw = pd.read_csv(
        Path(__file__).resolve().parents[1] / "data/sample/beijing_multisite_features.csv"
    )
    data = prepare_features(raw)
    first = data.event_time.min() + pd.Timedelta(days=4)
    samples = to_beijing_stream(data)
    history = tuple(s for s in samples if s.forecast_at < first and s.label_available_at <= first)
    stream = tuple(s for s in samples if s.forecast_at >= first)
    assert any(s.label_available_at == first for s in history)

    class FitBoundaryChecked(Exception):
        pass

    class BoundaryInspector(TrainerAdapter):
        dataset = "beijing"
        feature_schema = BEIJING_FEATURES
        requires_validation = True

        def fit(self, examples):
            raise AssertionError("No estimator fitting in boundary inspection")

        def predict(self, estimator, features):
            raise AssertionError("No inference in boundary inspection")

        def fit_with_validation(self, training, validation, **kwargs):
            assert training and validation
            assert all(
                s.forecast_at + pd.Timedelta(hours=1) < first for s in (*training, *validation)
            )
            assert not ({s.sample_id for s in training} & {s.sample_id for s in validation})
            raise FitBoundaryChecked

    with pytest.raises(FitBoundaryChecked):
        run_replay(
            BoundaryInspector(),
            NoUpdatePolicy(),
            history,
            stream,
            ReplayConfig(
                training_window_days=2,
                validation_window_days=1,
                min_training_samples=1,
                min_validation_samples=1,
                strict_initial_targets=True,
            ),
        )


@pytest.mark.parametrize("value", [None, 0, 1, "true"])
def test_strict_initial_targets_requires_boolean(value):
    from models.update_policies.replay import ReplayConfig

    with pytest.raises(ValueError, match="Boolean"):
        ReplayConfig(strict_initial_targets=value)


def observations():
    frames = []

    for station, offset in (("A", 0), ("B", 100)):
        frame = pd.DataFrame(
            {
                "station_id": station,
                "event_time": pd.date_range(
                    "2015-12-31T00:00:00Z",
                    periods=30,
                    freq="h",
                ),
                "pm25_ug_m3": np.arange(30) + offset,
                "temperature_c": 20.0,
                "relative_humidity_pct": 70.0,
                "wind_speed_m_s": 2.0,
                "wind_direction_deg": 90.0,
                "precipitation_mm": 0.0,
            }
        )
        frames.append(frame)

    return pd.concat(frames, ignore_index=True)


def test_target_and_lags_are_station_local():
    data = prepare_features(observations())

    assert len(data) == 58

    for station, offset in (("A", 0), ("B", 100)):
        rows = data.loc[data.station_id.eq(station)]

        row = rows.loc[rows.pm25_ug_m3.eq(offset + 24)].iloc[0]

        assert row.target == offset + 25
        assert row.pm25_lag_1h == offset + 23
        assert row.pm25_lag_3h == offset + 21
        assert row.pm25_lag_24h == offset

        assert row.target_time - row.event_time == (pd.Timedelta(hours=1))


def test_local_calendar_and_nan_preserved():
    data = prepare_features(observations())
    row = data.iloc[0]

    assert row.hour == 8
    assert row.weekday == 3
    assert row.month == 12

    assert pd.isna(row.pm25_lag_24h)

    for column in ("hour", "weekday", "month"):
        assert str(data[column].dtype) == "int64"


def test_gap_is_rejected_before_shift():
    frame = observations().drop(index=5)

    with pytest.raises(ValueError, match="Non-contiguous"):
        prepare_features(frame)


def test_missing_pm25_removed_after_lag_creation():
    frame = observations()
    frame.loc[5, "pm25_ug_m3"] = np.nan

    data = prepare_features(frame)

    station_a = data.loc[data.station_id.eq("A")]

    assert not station_a.pm25_ug_m3.isin([4, 5]).any()

    row = station_a.loc[station_a.pm25_ug_m3.eq(6)].iloc[0]

    assert pd.isna(row.pm25_lag_1h)


def test_persistence_metrics():
    data = prepare_features(observations())

    result = persistence_metrics(data)

    assert result["samples"] == 58
    assert result["mae"] == 1.0
    assert result["rmse"] == 1.0


def _integration_observations():
    frames = []

    for station, offset in (("A", 0), ("B", 20)):
        hours = np.arange(144)

        frames.append(
            pd.DataFrame(
                {
                    "station_id": station,
                    "event_time": pd.date_range(
                        "2015-10-01T00:00:00Z",
                        periods=144,
                        freq="h",
                    ),
                    "pm25_ug_m3": (50.0 + offset + 12.0 * np.sin(hours / 8)),
                    "temperature_c": 20.0,
                    "relative_humidity_pct": 70.0,
                    "wind_speed_m_s": 2.0,
                    "wind_direction_deg": 90.0,
                    "precipitation_mm": 0.0,
                }
            )
        )

    return pd.concat(frames, ignore_index=True)


def _integration_stream():
    from models.update_policies.beijing import to_beijing_stream

    return to_beijing_stream(prepare_features(_integration_observations()))


def test_beijing_stream_identity_and_delay():
    samples = _integration_stream()

    assert len(samples) == 286

    assert len({sample.sample_id for sample in samples}) == len(samples)

    for sample in samples:
        assert (sample.label_available_at - sample.forecast_at).total_seconds() == 3600

        assert sample.baseline == sample.features[1]
        assert len(sample.features) == 13


def test_beijing_adapter_requires_validation():
    from models.update_policies.beijing import BeijingTrainer

    adapter = BeijingTrainer()

    assert adapter.requires_validation

    with pytest.raises(ValueError, match="explicit validation"):
        adapter.fit(())


def test_official_beijing_trainer_replay():
    from models.update_policies.beijing import BeijingTrainer
    from models.update_policies.policies import NoUpdatePolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    samples = _integration_stream()

    first_time = samples[144].forecast_at

    history = tuple(
        s for s in samples if s.forecast_at < first_time and s.label_available_at <= first_time
    )

    stream = tuple(s for s in samples if s.forecast_at >= first_time)

    adapter = BeijingTrainer()

    config = ReplayConfig(
        training_window_days=1,
        validation_window_days=1,
        min_training_samples=24,
        min_validation_samples=12,
    )

    result = run_replay(
        adapter,
        NoUpdatePolicy(),
        history,
        stream,
        config,
    )

    assert result.retrain_count == 0

    assert result.initial_fingerprint == (result.final_fingerprint)

    assert len(result.predictions) == len(stream)

    assert result.sample_ids == tuple(sample.sample_id for sample in stream)

    assert all(prediction.prediction >= 0 for prediction in result.predictions)


def test_official_beijing_periodic_replay():
    from models.update_policies.beijing import BeijingTrainer
    from models.update_policies.policies import PeriodicPolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    samples = _integration_stream()

    first_time = samples[144].forecast_at

    history = tuple(
        s for s in samples if s.forecast_at < first_time and s.label_available_at <= first_time
    )

    stream = tuple(s for s in samples if s.forecast_at >= first_time)

    adapter = BeijingTrainer()

    config = ReplayConfig(
        training_window_days=1,
        validation_window_days=1,
        min_training_samples=24,
        min_validation_samples=12,
    )

    result = run_replay(
        adapter,
        PeriodicPolicy(
            start_at=first_time,
            interval_days=1,
        ),
        history,
        stream,
        config,
    )

    assert len(result.predictions) == len(stream)
    assert result.retrain_count > 0
    assert result.failed_updates == 0

    assert result.retrain_count == (
        result.accepted_updates + result.rejected_updates + result.failed_updates
    )

    for event in result.retrain_events:
        assert event.training_succeeded
        assert event.training_ids
        assert event.validation_ids
        assert event.fit_cpu_seconds is not None
        assert event.fit_cpu_seconds >= 0
        assert event.candidate_evaluation_cpu_seconds is not None
        assert event.cpu_seconds >= (event.fit_cpu_seconds + event.candidate_evaluation_cpu_seconds)

        assert not (set(event.training_ids) & set(event.validation_ids))


def test_beijing_adapter_rejects_future_label():
    from models.update_policies.adapters import to_training_example
    from models.update_policies.beijing import BeijingTrainer

    sample = _integration_stream()[0]

    example = to_training_example(
        sample,
        sample.label_available_at,
    )

    adapter = BeijingTrainer()

    with pytest.raises(ValueError, match="Future label"):
        adapter._to_frame(
            (example,),
            sample.forecast_at,
        )


@pytest.mark.parametrize("delay", [0, 24, 72])
def test_beijing_configurable_label_delay(delay):
    from datetime import timedelta

    from models.update_policies.adapters import to_training_example
    from models.update_policies.beijing import BeijingTrainer, to_beijing_stream

    frame = prepare_features(_integration_observations())
    reference = to_beijing_stream(frame)
    samples = to_beijing_stream(frame, label_delay_hours=delay)

    assert tuple(s.sample_id for s in samples) == tuple(s.sample_id for s in reference)

    for sample, original in zip(samples, reference, strict=True):
        assert sample.forecast_at == original.forecast_at
        assert sample.actual == original.actual
        assert sample.baseline == original.baseline

        assert sample.label_available_at == (sample.forecast_at + timedelta(hours=1 + delay))

        example = to_training_example(sample, sample.label_available_at)

        converted = BeijingTrainer._to_frame(
            (example,),
            sample.label_available_at,
        )

        assert converted.iloc[0]["target_time"] == (sample.forecast_at + timedelta(hours=1))

        with pytest.raises(ValueError, match="Future label"):
            to_training_example(
                sample,
                sample.label_available_at - timedelta(seconds=1),
            )


@pytest.mark.parametrize("delay", [24, 72])
def test_official_trainer_delayed_replay(delay):
    from models.update_policies.beijing import BeijingTrainer, to_beijing_stream
    from models.update_policies.policies import PeriodicPolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    raw = _integration_observations()
    earlier = raw.copy()
    earlier["event_time"] -= pd.Timedelta(days=6)

    frame = prepare_features(pd.concat([earlier, raw], ignore_index=True))

    samples = to_beijing_stream(frame, label_delay_hours=delay)
    first_time = samples[-120].forecast_at

    history = tuple(
        s for s in samples if s.forecast_at < first_time and s.label_available_at <= first_time
    )

    pending_history = tuple(s for s in samples if s.forecast_at < first_time < s.label_available_at)

    stream = tuple(s for s in samples if s.forecast_at >= first_time)

    assert pending_history

    config = ReplayConfig(
        training_window_days=1,
        validation_window_days=1,
        min_training_samples=24,
        min_validation_samples=12,
        beijing_label_delay_hours=delay,
    )

    result = run_replay(
        BeijingTrainer(),
        PeriodicPolicy(start_at=first_time, interval_days=1),
        history,
        stream,
        config,
        pending_history=pending_history,
    )

    assert result.sample_ids == tuple(s.sample_id for s in stream)
    assert result.retrain_count > 0
    assert result.failed_updates == 0

    available = {s.sample_id: s.label_available_at for s in samples}

    for event in result.retrain_events:
        assert all(
            available[sample_id] <= event.timestamp
            for sample_id in event.training_ids + event.validation_ids
        )

        assert not (set(event.training_ids) & set(event.validation_ids))


@pytest.mark.parametrize("invalid", [-1, 1, 48, True, 24.0])
def test_invalid_additional_label_delay(invalid):
    from models.update_policies.beijing import to_beijing_stream
    from models.update_policies.replay import ReplayConfig

    with pytest.raises(ValueError, match="label delay"):
        ReplayConfig(beijing_label_delay_hours=invalid)

    with pytest.raises(ValueError, match="label delay"):
        to_beijing_stream(
            prepare_features(_integration_observations()),
            label_delay_hours=invalid,
        )


def _shared_adapter_fixture(delay):
    from models.update_policies.acceptance import BEIJING_FEATURES

    forecast = pd.Timestamp("2015-10-01T00:00:00Z")
    target = forecast + pd.Timedelta(hours=1)

    row = dict.fromkeys(BEIJING_FEATURES, 1.0)
    row.update(
        station_id="A",
        pm25_ug_m3=20.0,
        hour=8,
        weekday=3,
        month=10,
        event_time=forecast,
        city="Beijing",
    )

    features = pd.DataFrame([row])

    labels = pd.DataFrame(
        [
            {
                "station_id": "A",
                "target_time": target,
                "actual_pm25_ug_m3": 25.0,
                "label_available_at": target + pd.Timedelta(hours=delay),
                "delay_hours": delay,
            }
        ]
    )

    return features, labels


@pytest.mark.parametrize("delay", [0, 24, 72])
def test_shared_adapter_uses_official_labels(delay):
    from models.update_policies.beijing import to_shared_beijing_stream

    features, labels = _shared_adapter_fixture(delay)

    before_features = features.copy(deep=True)
    before_labels = labels.copy(deep=True)

    samples = to_shared_beijing_stream(
        features,
        labels,
        label_delay_hours=delay,
    )

    assert len(samples) == 1

    sample = samples[0]

    assert sample.actual == 25.0
    assert sample.baseline == 20.0
    assert sample.label_available_at == labels.iloc[0]["label_available_at"]

    pd.testing.assert_frame_equal(features, before_features)
    pd.testing.assert_frame_equal(labels, before_labels)


@pytest.mark.parametrize(
    "case",
    [
        "duplicate_features",
        "duplicate_labels",
        "incorrect_availability",
        "incorrect_delay",
        "missing_feature",
        "missing_label",
        "naive_timestamp",
        "negative_target",
        "different_city",
    ],
)
def test_shared_adapter_rejects_invalid_contract(case):
    from models.update_policies.beijing import to_shared_beijing_stream

    features, labels = _shared_adapter_fixture(24)

    if case == "duplicate_features":
        features = pd.concat([features, features], ignore_index=True)
    elif case == "duplicate_labels":
        labels = pd.concat([labels, labels], ignore_index=True)
    elif case == "incorrect_availability":
        labels["label_available_at"] += pd.Timedelta(hours=1)
    elif case == "incorrect_delay":
        labels["delay_hours"] = 72
    elif case == "missing_feature":
        features = features.drop(columns=["pm25_lag_1h"])
    elif case == "missing_label":
        labels = labels.drop(columns=["actual_pm25_ug_m3"])
    elif case == "naive_timestamp":
        features["event_time"] = features["event_time"].dt.tz_localize(None)
    elif case == "negative_target":
        labels["actual_pm25_ug_m3"] = -1.0
    elif case == "different_city":
        features["city"] = "Hanoi"

    with pytest.raises(ValueError):
        to_shared_beijing_stream(
            features,
            labels,
            label_delay_hours=24,
        )


def test_shared_adapter_does_not_create_missing_ground_truth():
    from models.update_policies.beijing import to_shared_beijing_stream

    features, labels = _shared_adapter_fixture(0)

    labels["actual_pm25_ug_m3"] = float("nan")

    with pytest.raises(ValueError, match="Empty shared supervised"):
        to_shared_beijing_stream(
            features,
            labels,
            label_delay_hours=0,
        )


def test_beijing_exclusive_replay_end():
    from models.update_policies.beijing import BeijingTrainer
    from models.update_policies.policies import NoUpdatePolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    samples = _integration_stream()
    first = samples[144].forecast_at

    history = tuple(s for s in samples if s.forecast_at < first and s.label_available_at <= first)
    stream = tuple(s for s in samples if s.forecast_at >= first)
    end = stream[-1].forecast_at + pd.Timedelta(hours=1)

    config = ReplayConfig(
        training_window_days=1,
        validation_window_days=1,
        min_training_samples=24,
        min_validation_samples=12,
    )

    result = run_replay(
        BeijingTrainer(),
        NoUpdatePolicy(),
        history,
        stream,
        config,
        replay_end_exclusive=end,
    )

    expected = tuple(s.sample_id for s in stream if s.label_available_at < end)

    assert result.sample_ids == expected
    assert len(result.predictions) < len(stream)
    assert all(p.label_available_at < end for p in result.predictions)
    assert result.retrain_count == 0

    unbounded = run_replay(
        BeijingTrainer(),
        NoUpdatePolicy(),
        history,
        stream,
        config,
    )

    assert len(unbounded.predictions) == len(stream)

    expected_predictions = tuple(p for p in unbounded.predictions if p.label_available_at < end)

    assert result.predictions == expected_predictions


def test_beijing_replay_rejects_forecast_outside_end():
    from models.update_policies.beijing import BeijingTrainer
    from models.update_policies.policies import NoUpdatePolicy
    from models.update_policies.replay import ReplayConfig, run_replay

    samples = _integration_stream()
    first = samples[144].forecast_at

    history = tuple(s for s in samples if s.forecast_at < first and s.label_available_at <= first)
    stream = tuple(s for s in samples if s.forecast_at >= first)

    config = ReplayConfig(
        training_window_days=1,
        validation_window_days=1,
        min_training_samples=24,
        min_validation_samples=12,
    )

    with pytest.raises(ValueError, match="Forecast outside"):
        run_replay(
            BeijingTrainer(),
            NoUpdatePolicy(),
            history,
            stream,
            config,
            replay_end_exclusive=stream[-1].forecast_at,
        )
