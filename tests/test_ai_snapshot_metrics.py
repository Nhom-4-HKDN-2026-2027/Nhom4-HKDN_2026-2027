from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from retraining.ai_snapshot_metrics import AIReplaySnapshotMetrics


def make_result():
    return SimpleNamespace(
        dataset="beijing",
        policy="PeriodicPolicy",
        predictions=(),
        drift_events=(object(),),
        retrain_events=(
            SimpleNamespace(
                attempt_id=1,
                cpu_seconds=0.2,
                training_succeeded=True,
                accepted=True,
            ),
        ),
        initial_training_cpu_seconds=0.5,
        retraining_cpu_seconds=0.2,
    )


def make_metrics():
    meter = Mock()
    gauges = {}

    def create_gauge(name, **kwargs):
        gauges[name] = Mock()
        return gauges[name]

    meter.create_gauge.side_effect = create_gauge
    return AIReplaySnapshotMetrics(meter), meter, gauges


def test_snapshot_records_cpu_counts_and_outcomes():
    metrics, meter, gauges = make_metrics()
    metrics.record(make_result(), model_name="pm25_forecasting")

    assert gauges["ai_replay_drift_events"].set.call_args.args[0] == 1
    assert gauges["ai_replay_update_attempts"].set.call_args.args[0] == 1
    assert gauges["ai_replay_initial_cpu"].set.call_args.args[0] == 0.5
    assert gauges["ai_replay_update_attempt_cpu"].set.call_args.args[0] == 0.2

    outcomes = {
        call.args[1]["outcome"]: call.args[0]
        for call in gauges["ai_replay_update_outcomes"].set.call_args_list
    }
    assert outcomes == {"accepted": 1, "rejected": 0, "failed": 0}
    meter.create_counter.assert_not_called()


def test_repeated_snapshot_sets_same_value_without_incrementing():
    metrics, meter, gauges = make_metrics()
    result = make_result()
    metrics.record(result, model_name="pm25_forecasting")
    metrics.record(result, model_name="pm25_forecasting")

    calls = gauges["ai_replay_update_attempts"].set.call_args_list
    assert [call.args[0] for call in calls] == [1, 1]
    assert calls[0].args[1] == calls[1].args[1]
    meter.create_counter.assert_not_called()


def test_invalid_summary_exports_nothing():
    metrics, _, gauges = make_metrics()
    result = make_result()
    result.retraining_cpu_seconds = 99

    with pytest.raises(ValueError, match="accounting"):
        metrics.record(result, model_name="pm25_forecasting")

    for gauge in gauges.values():
        gauge.set.assert_not_called()


@pytest.mark.parametrize("model_name", ["", " ", None])
def test_invalid_labels_export_nothing(model_name):
    metrics, _, gauges = make_metrics()

    with pytest.raises(ValueError, match="model_name"):
        metrics.record(make_result(), model_name=model_name)

    for gauge in gauges.values():
        gauge.set.assert_not_called()


def history_row(window=90, delay=24):
    return {
        "experiment_id": f"nov2015_ai_rc2_{window}d",
        "training_window_days": str(window),
        "delay_hours": str(delay),
        "policy": "Weekly",
        "training_attempts": "2",
        "accepted_updates": "0",
        "rejected_updates": "1",
        "failed_updates": "1",
        "drift_events": "3",
        "retrain_cpu_seconds": "0.2",
        "candidate_evaluation_cpu_seconds": "0.1",
        "update_attempt_cpu_seconds": "0.5",
    }


def test_history_snapshots_distinguish_window_delay_and_experiment():
    metrics, meter, gauges = make_metrics()
    for window, delay in ((90, 0), (90, 24), (365, 24)):
        metrics.record_history(history_row(window, delay), model_name="pm25")
    calls = gauges["ai_replay_update_attempts"].set.call_args_list
    dimensions = {
        (
            call.args[1]["experiment_id"],
            call.args[1]["training_window_days"],
            call.args[1]["delay_hours"],
        )
        for call in calls
    }
    assert len(dimensions) == 3
    assert all("run_id" not in call.args[1] for call in calls)
    gauges["ai_replay_initial_cpu"].set.assert_not_called()
    assert gauges["ai_replay_update_fit_cpu"].set.call_args.args[0] == 0.2
    assert gauges["ai_replay_candidate_evaluation_cpu"].set.call_args.args[0] == 0.1
    meter.create_counter.assert_not_called()


@pytest.mark.parametrize(
    "field,value",
    [
        ("update_attempt_cpu_seconds", "nan"),
        ("update_attempt_cpu_seconds", "0.1"),
        ("failed_updates", "2"),
        ("training_window_days", "180"),
        ("delay_hours", "48"),
        ("retrain_cpu_seconds", ""),
    ],
)
def test_invalid_history_snapshot_emits_nothing(field, value):
    metrics, _, gauges = make_metrics()
    row = {**history_row(), field: value}
    with pytest.raises(ValueError):
        metrics.record_history(row, model_name="pm25")
    for gauge in gauges.values():
        gauge.set.assert_not_called()


def test_partial_snapshot_context_is_rejected():
    metrics, _, gauges = make_metrics()
    with pytest.raises(ValueError, match="together"):
        metrics.record(make_result(), model_name="pm25", experiment_id="test")
    for gauge in gauges.values():
        gauge.set.assert_not_called()
