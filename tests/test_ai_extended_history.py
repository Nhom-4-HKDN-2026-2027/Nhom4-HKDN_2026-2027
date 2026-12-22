import csv

import pytest

from retraining.ai_extended_history import (
    EXTENDED_COLUMNS,
    validate_extended_history,
)


def observation():
    return {
        "sim_time": "2015-11-01T01:00:00Z",
        "policy": "Weekly",
        "delay_hours": 24,
        "matched": 2,
        "mae": 1.0,
        "rmse": 2.0,
        "retrain_cpu_seconds": 0.5,
        "training_attempts": 1,
        "accepted_updates": 0,
        "experiment_id": "test_90d",
        "execution_id": "execution-1",
        "run_id": "run-1",
        "training_window_days": 90,
        "rejected_updates": 1,
        "failed_updates": 0,
        "candidate_evaluation_cpu_seconds": 0.1,
        "update_attempt_cpu_seconds": 0.8,
        "drift_events": 1,
    }


def validate(tmp_path, rows):
    path = tmp_path / "extended.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXTENDED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return validate_extended_history(
        path,
        experiment_id="test_90d",
        training_window_days=90,
    )


def test_valid_history(tmp_path):
    first = observation()
    second = {**first, "sim_time": "2015-11-01T02:00:00Z", "matched": 3}
    assert validate(tmp_path, [first, second]) == (2, 1)


@pytest.mark.parametrize(
    "field,value",
    [
        ("experiment_id", "another_experiment"),
        ("training_window_days", 365),
        ("accepted_updates", 1),
        ("drift_events", -1),
        ("candidate_evaluation_cpu_seconds", ""),
        ("candidate_evaluation_cpu_seconds", "nan"),
        ("update_attempt_cpu_seconds", 0.4),
        ("execution_id", ""),
    ],
)
def test_invalid_observation(tmp_path, field, value):
    row = {**observation(), field: value}
    with pytest.raises(ValueError, match="Extended history line 2"):
        validate(tmp_path, [row])


def test_configuration_cannot_switch_execution(tmp_path):
    first = observation()
    second = {
        **first,
        "sim_time": "2015-11-01T02:00:00Z",
        "execution_id": "execution-2",
        "run_id": "run-2",
    }
    with pytest.raises(ValueError, match="Multiple executions"):
        validate(tmp_path, [first, second])


def test_drift_count_cannot_decrease(tmp_path):
    first = observation()
    second = {
        **first,
        "sim_time": "2015-11-01T02:00:00Z",
        "drift_events": 0,
    }
    with pytest.raises(ValueError, match="decreased"):
        validate(tmp_path, [first, second])


def test_missing_labels_have_empty_errors(tmp_path):
    row = {**observation(), "matched": 0, "mae": "", "rmse": ""}
    assert validate(tmp_path, [row]) == (1, 1)


def test_duplicate_timestamp_is_rejected(tmp_path):
    row = observation()
    with pytest.raises(ValueError, match="Duplicate"):
        validate(tmp_path, [row, row])


def test_empty_history_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Empty"):
        validate(tmp_path, [])
