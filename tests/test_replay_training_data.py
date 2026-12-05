import pandas as pd
import pytest

from retraining.replay_data import prepare_matured_training_data


def sample_data():
    features = pd.DataFrame(
        {
            "station_id": ["beijing_A"],
            "event_time": ["2016-01-01T00:00:00Z"],
            "pm25_ug_m3": [20.0],
        }
    )
    labels = pd.DataFrame(
        {
            "station_id": ["beijing_A"],
            "target_time": ["2016-01-01T01:00:00Z"],
            "actual_pm25_ug_m3": [25.0],
            "label_available_at": ["2016-01-02T01:00:00Z"],
        }
    )
    return features, labels


def test_future_label_cannot_enter_training():
    features, labels = sample_data()
    result = prepare_matured_training_data(features, labels, as_of="2016-01-02T00:00:00Z")
    assert result.empty


def test_label_is_usable_at_exact_arrival_time():
    features, labels = sample_data()
    result = prepare_matured_training_data(features, labels, as_of="2016-01-02T01:00:00Z")
    assert len(result) == 1
    assert result.iloc[0]["target"] == 25.0


def test_missing_label_is_not_imputed():
    features, labels = sample_data()
    labels["actual_pm25_ug_m3"] = float("nan")
    result = prepare_matured_training_data(features, labels, as_of="2016-01-02T01:00:00Z")
    assert result.empty


def test_duplicate_label_is_rejected():
    features, labels = sample_data()
    labels = pd.concat([labels, labels], ignore_index=True)
    with pytest.raises(ValueError, match="Duplicate label"):
        prepare_matured_training_data(features, labels, as_of="2016-01-02T01:00:00Z")
