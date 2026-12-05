import pytest

from retraining.policy_gate import passes_quality_gate


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({}, True),
        ({"candidate_mae": 9.9}, False),
        ({"candidate_rmse": 20.3}, False),
        ({"persistence_mae": 9.0}, False),
        ({"persistence_rmse": 18.0}, False),
        ({"champion_mae": 0.0}, False),
    ],
)
def test_quality_gate(changes, expected):
    metrics = {
        "candidate_mae": 9.0,
        "candidate_rmse": 18.0,
        "persistence_mae": 12.0,
        "persistence_rmse": 22.0,
        "champion_mae": 10.0,
        "champion_rmse": 20.0,
    }
    metrics.update(changes)
    assert passes_quality_gate(**metrics) is expected


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -1, True])
def test_invalid_metric_is_rejected(invalid):
    with pytest.raises(ValueError):
        passes_quality_gate(
            candidate_mae=invalid,
            candidate_rmse=18.0,
            persistence_mae=12.0,
            persistence_rmse=22.0,
            champion_mae=10.0,
            champion_rmse=20.0,
        )
