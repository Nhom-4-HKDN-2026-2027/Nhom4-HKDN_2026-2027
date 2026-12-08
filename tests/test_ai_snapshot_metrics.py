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
