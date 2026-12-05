import json
from dataclasses import replace
from datetime import datetime, timezone
from unittest.mock import Mock

import pytest
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import InMemoryMetricReader

from retraining.metrics import MetricsRunLogger, RetrainingMetrics
from retraining.run_logger import JsonlRunLogger
from retraining.types import RetrainingRunRecord


@pytest.fixture
def telemetry():
    reader = InMemoryMetricReader()
    provider = MeterProvider(metric_readers=[reader])
    yield provider.get_meter("test-retraining"), reader
    provider.shutdown()


def make_record(**changes):
    now = datetime(2026, 12, 4, tzinfo=timezone.utc)
    record = RetrainingRunRecord(
        run_id="workflow-1",
        trigger_type="scheduled",
        requested_at=now,
        started_at=now,
        finished_at=now,
        cpu_seconds=0.25,
        status="rejected",
        promoted=False,
        candidate_version="2",
    )
    return replace(record, **changes)


def make_observer(meter, policy="periodic"):
    return RetrainingMetrics(
        meter,
        model_name="pm25_forecasting",
        policy=policy,
        environment="replay",
    )


def points(reader, name):
    data = reader.get_metrics_data()
    if data is None:
        return []

    return [
        point
        for resource in data.resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
        if metric.name == name
        for point in metric.data.data_points
    ]


def total(reader, name):
    return sum(point.value for point in points(reader, name))


@pytest.mark.parametrize("status", ["succeeded", "rejected", "failed"])
def test_attempt_records_cpu_and_count(telemetry, status):
    meter, reader = telemetry
    observer = make_observer(meter)

    assert observer.record(make_record(status=status))
    assert total(reader, "model_retrain_cpu") == pytest.approx(0.25)
    assert total(reader, "model_retraining_runs") == 1
    assert total(reader, "model_retrain") == 0


def test_skipped_run_is_not_counted(telemetry):
    meter, reader = telemetry
    observer = make_observer(meter)

    assert not observer.record(make_record(status="skipped"))
    assert total(reader, "model_retrain_cpu") == 0
    assert total(reader, "model_retraining_runs") == 0


def test_successful_promotion_is_counted(telemetry):
    meter, reader = telemetry
    observer = make_observer(meter)

    observer.record(make_record(status="succeeded", promoted=True))

    assert total(reader, "model_retrain") == 1


def test_duplicate_run_is_counted_once(telemetry):
    meter, reader = telemetry
    observer = make_observer(meter)
    record = make_record()

    assert observer.record(record)
    assert not observer.record(record)
    assert total(reader, "model_retraining_runs") == 1
    assert total(reader, "model_retrain_cpu") == pytest.approx(0.25)


@pytest.mark.parametrize("cpu", [-1, float("nan"), float("inf"), True])
def test_invalid_cpu_is_rejected(telemetry, cpu):
    meter, reader = telemetry
    observer = make_observer(meter)

    with pytest.raises(ValueError, match="cpu_seconds"):
        observer.record(make_record(cpu_seconds=cpu))

    assert total(reader, "model_retraining_runs") == 0


def test_policy_labels_and_no_run_id_label(telemetry):
    meter, reader = telemetry

    make_observer(meter, "periodic").record(make_record(run_id="run-a"))
    make_observer(meter, "error_threshold").record(make_record(run_id="run-b"))

    recorded = points(reader, "model_retraining_runs")
    assert {point.attributes["policy"] for point in recorded} == {
        "periodic",
        "error_threshold",
    }
    for point in recorded:
        assert "run_id" not in point.attributes
        assert "event_id" not in point.attributes


def test_jsonl_record_is_preserved(telemetry, tmp_path):
    meter, reader = telemetry
    path = tmp_path / "runs.jsonl"
    record = make_record()
    run_logger = MetricsRunLogger(
        JsonlRunLogger(path),
        make_observer(meter),
    )

    run_logger.record(record)

    assert json.loads(path.read_text(encoding="utf-8")) == record.as_dict()
    assert total(reader, "model_retraining_runs") == 1


def test_metric_failure_does_not_break_jsonl(tmp_path):
    path = tmp_path / "runs.jsonl"
    observer = Mock()
    observer.record.side_effect = RuntimeError("Telemetry unavailable")
    record = make_record()

    MetricsRunLogger(JsonlRunLogger(path), observer).record(record)

    assert json.loads(path.read_text(encoding="utf-8")) == record.as_dict()


def test_sink_failure_still_attempts_metrics(telemetry):
    meter, reader = telemetry
    sink = Mock()
    sink.record.side_effect = OSError("Disk unavailable")
    run_logger = MetricsRunLogger(sink, make_observer(meter))

    with pytest.raises(OSError, match="Disk unavailable"):
        run_logger.record(make_record())

    assert total(reader, "model_retraining_runs") == 1


def test_training_cpu_records_once(telemetry):
    from retraining.metrics import TrainingMetrics
    from retraining.types import TrainingArtifact

    meter, reader = telemetry
    observer = TrainingMetrics(
        meter,
        model_name="pm25_forecasting",
        policy="periodic",
    )
    artifact = TrainingArtifact(
        run_id="training-run-1",
        metadata={"metrics": {"train_cpu_seconds": 0.5}},
    )

    assert observer.record_artifact(artifact)
    assert not observer.record_artifact(artifact)

    recorded = points(reader, "model_retrain_duration")
    assert len(recorded) == 1
    assert recorded[0].sum == pytest.approx(0.5)
    assert recorded[0].count == 1


def test_missing_training_cpu_is_not_recorded_as_zero(telemetry):
    from retraining.metrics import TrainingMetrics
    from retraining.types import TrainingArtifact

    meter, reader = telemetry
    observer = TrainingMetrics(
        meter,
        model_name="pm25_forecasting",
        policy="periodic",
    )

    with pytest.raises(ValueError, match="train_cpu_seconds"):
        observer.record_artifact(TrainingArtifact(run_id="missing-cpu"))

    assert points(reader, "model_retrain_duration") == []


def test_training_metric_failure_preserves_artifact():
    from retraining.metrics import ObservedTrainer
    from retraining.types import TrainingArtifact

    artifact = TrainingArtifact(run_id="training-run-1")
    trainer = Mock()
    trainer.train.return_value = artifact
    observer = Mock()
    observer.record_artifact.side_effect = RuntimeError("Exporter unavailable")

    result = ObservedTrainer(trainer, observer).train(
        "dataset",
        config="config",
        request="request",
    )

    assert result is artifact
    trainer.train.assert_called_once_with(
        "dataset",
        config="config",
        request="request",
    )
