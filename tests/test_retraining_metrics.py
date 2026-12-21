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


def test_workflow_history_counts_distinct_events_and_attempts(telemetry):
    from scripts.export_workflow_metrics import export_history

    meter, reader = telemetry
    event = {"event_type": "drift_detected", "event_id": "a"}
    run = make_record().as_dict()
    export_history(meter, "pm25", "weekly", [run, run], [event, event, {"event_type": "other"}])
    assert total(reader, "drift_detected") == 1
    assert total(reader, "model_retraining_runs") == 1
    assert total(reader, "model_retrain_cpu") == 0.25
    assert total(reader, "model_retrain") == 0


def test_follow_jsonl_handles_partial_writes_retries_and_rotation(telemetry, tmp_path, caplog):
    from scripts.export_workflow_metrics import JsonlTail, WorkflowMonitor

    meter, reader = telemetry
    monitor = WorkflowMonitor(meter, "pm25", "weekly", "live")
    path = tmp_path / "events.jsonl"
    tail = JsonlTail(path, monitor.event)
    tail.poll()
    event = json.dumps({"event_type": "drift_detected", "event_id": "a"})
    path.write_bytes(event.encode())
    tail.poll()
    assert total(reader, "drift_detected") == 0
    with path.open("a", encoding="utf8") as stream:
        stream.write("\n" + event + "\ninvalid\n")
    tail.poll()
    tail.poll()
    assert "Skipping invalid row" in caplog.text
    assert total(reader, "drift_detected") == 1
    path.rename(tmp_path / "old.jsonl")
    path.write_text('{"schema_version":"drift_event/1.0","event_id":"b"}\n')
    tail.poll()
    assert total(reader, "drift_detected") == 2
    with pytest.raises(ValueError, match="Unexpected model"):
        monitor.event({"event_type": "drift_detected", "model_name": "wrong", "event_id": "c"})
    monitor.event({"event_type": "drift_check_ok", "event_id": "d"})
    assert total(reader, "drift_detected") == 2


def test_follow_run_totals(telemetry, tmp_path):
    from scripts.export_workflow_metrics import JsonlTail, WorkflowMonitor

    meter, reader = telemetry
    monitor = WorkflowMonitor(meter, "pm25", "weekly", "live")
    path = tmp_path / "runs.jsonl"
    tail = JsonlTail(path, monitor.run)
    first = json.dumps(make_record().as_dict())
    second = json.dumps(make_record(run_id="two", status="succeeded", promoted=True).as_dict())
    path.write_text(first + "\n")
    tail.poll()
    with path.open("a") as stream:
        stream.write(first + "\n" + second + "\n")
    tail.poll()
    assert total(reader, "model_retraining_runs") == 2
    assert total(reader, "model_retrain_cpu") == 0.5
    assert total(reader, "model_retrain") == 1


def rollback_row(**changes):
    return {
        "timestamp": "2016-02-01T14:00:00Z",
        "event": "MODEL_ROLLBACK",
        "dry_run": False,
        "model_name": "pm25",
        "alias": "champion",
        "from_version": "2",
        "to_version": "1",
        **changes,
    }


def test_rollback_snapshot_filters_and_deduplicates(telemetry):
    from scripts.export_workflow_metrics import export_history

    meter, reader = telemetry
    rows = [
        rollback_row(),
        rollback_row(timestamp="2016-02-01T21:00:00+07:00", from_version=2),
        rollback_row(timestamp="2016-02-01T15:00:00Z", event="WATCHDOG_ROLLBACK"),
        rollback_row(timestamp="2016-02-01T15:00:01Z", event="WATCHDOG_ROLLBACK_ERROR"),
        rollback_row(timestamp="2016-02-01T15:00:02Z", dry_run=True),
        rollback_row(timestamp="2016-02-01T15:00:03Z", dry_run=None),
        rollback_row(timestamp="2016-02-01T15:00:04Z", model_name="other"),
        rollback_row(timestamp="2016-02-02T14:00:00Z"),
        rollback_row(timestamp="2016-02-04T14:00:00Z"),
    ]
    export_history(meter, "pm25", "watchdog", [], [], rows)
    (point,) = points(reader, "model_rollback")
    assert point.value == 3
    assert point.attributes == {
        "model_name": "pm25",
        "environment": "history",
        "policy": "watchdog",
    }
    assert total(reader, "drift_detected") == 0
    assert total(reader, "model_retrain") == 0


def test_follow_rollback_rotation_and_invalid_rows(telemetry, tmp_path, caplog):
    from scripts.export_workflow_metrics import JsonlTail, RollbackMonitor

    meter, reader = telemetry
    monitor = RollbackMonitor(meter, {"model_name": "pm25", "environment": "live"})
    path = tmp_path / "rollback_audit.jsonl"
    tail = JsonlTail(path, monitor.record)
    tail.poll()
    assert total(reader, "model_rollback") == 0
    rows = [rollback_row(to_version="2"), rollback_row(timestamp="bad"), rollback_row()]
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    tail.poll()
    assert total(reader, "model_rollback") == 1
    assert "Skipping invalid row" in caplog.text
    path.rename(tmp_path / "archive.jsonl")
    path.write_text(json.dumps(rollback_row()) + "\n")
    tail.poll()
    assert total(reader, "model_rollback") == 1


def test_rollback_metric_absent_when_audit_not_configured(telemetry):
    from scripts.export_workflow_metrics import export_history

    meter, reader = telemetry
    export_history(meter, "pm25", "watchdog", [], [])
    assert not points(reader, "model_rollback")
