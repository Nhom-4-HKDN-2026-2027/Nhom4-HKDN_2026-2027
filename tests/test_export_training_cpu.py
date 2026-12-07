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
