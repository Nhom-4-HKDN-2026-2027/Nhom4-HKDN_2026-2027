from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from scripts import export_training_cpu as exporter


def make_run(cpu=0.5, status="FINISHED"):
    return SimpleNamespace(
        info=SimpleNamespace(status=status),
        data=SimpleNamespace(
            metrics={"train_cpu_seconds": cpu},
            tags={},
        ),
    )


def test_reads_measured_training_cpu():
    assert exporter.training_cpu(make_run()) == 0.5


@pytest.mark.parametrize("cpu", [None, float("nan"), float("inf"), -1, True, "0.5"])
def test_invalid_cpu_is_rejected(cpu):
    with pytest.raises(ValueError, match="train_cpu_seconds"):
        exporter.training_cpu(make_run(cpu=cpu))


def test_unfinished_run_is_rejected():
    with pytest.raises(ValueError, match="finished"):
        exporter.training_cpu(make_run(status="FAILED"))


def test_dry_run_does_not_create_metric_provider(monkeypatch):
    client = Mock()
    client.get_run.return_value = make_run()
    monkeypatch.setattr(exporter, "MlflowClient", Mock(return_value=client))

    provider = Mock(side_effect=AssertionError("Must not export during dry-run"))
    monkeypatch.setattr(exporter, "MeterProvider", provider)

    exporter.main(
        [
            "--run-id",
            "synthetic-test-run",
            "--model-name",
            "test-model",
            "--policy",
            "manual_test",
            "--dry-run",
        ]
    )

    client.get_run.assert_called_once_with("synthetic-test-run")
    provider.assert_not_called()


def validation_run():
    run = make_run()
    run.data.metrics.update(mae=13.0, persistence_mae=12.0)
    return run


def test_reads_candidate_and_persistence_from_same_run():
    assert exporter.validation_mae(validation_run()) == {
        "candidate": 13.0,
        "persistence": 12.0,
    }


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("mae", None),
        ("mae", float("nan")),
        ("persistence_mae", -1),
        ("persistence_mae", True),
    ],
)
def test_invalid_validation_metric_is_rejected(key, value):
    run = validation_run()
    run.data.metrics[key] = value
    with pytest.raises(ValueError, match=key):
        exporter.validation_mae(run)


def test_validation_dry_run_does_not_create_exporter(monkeypatch):
    client = Mock()
    client.get_run.return_value = validation_run()
    monkeypatch.setattr(exporter, "MlflowClient", Mock(return_value=client))
    provider = Mock(side_effect=AssertionError("Must not export"))
    monkeypatch.setattr(exporter, "MeterProvider", provider)

    exporter.main(
        [
            "--run-id",
            "synthetic-test-run",
            "--model-name",
            "test-model",
            "--policy",
            "manual_test",
            "--include-validation",
            "--dry-run",
        ]
    )

    provider.assert_not_called()


def test_validation_export_records_two_roles_and_one_cpu(monkeypatch):
    client = Mock()
    client.get_run.return_value = validation_run()
    monkeypatch.setattr(exporter, "MlflowClient", Mock(return_value=client))
    monkeypatch.setattr(exporter, "OTLPMetricExporter", Mock())
    monkeypatch.setattr(exporter, "PeriodicExportingMetricReader", Mock())
    monkeypatch.setattr(exporter.time, "sleep", Mock())

    meter = Mock()
    provider = Mock()
    provider.get_meter.return_value = meter
    provider.force_flush.return_value = True
    monkeypatch.setattr(exporter, "MeterProvider", Mock(return_value=provider))

    exporter.main(
        [
            "--run-id",
            "synthetic-test-run",
            "--model-name",
            "test-model",
            "--policy",
            "manual_test",
            "--include-validation",
            "--hold-seconds",
            "0",
        ]
    )

    histogram = meter.create_histogram.return_value
    histogram.record.assert_called_once()
    assert histogram.record.call_args.args[0] == 0.5
    attributes = histogram.record.call_args.args[1]

    gauge = meter.create_gauge.return_value
    assert gauge.set.call_count == 2
    gauge.set.assert_any_call(13.0, {**attributes, "validation_role": "candidate"})
    gauge.set.assert_any_call(12.0, {**attributes, "validation_role": "persistence"})
