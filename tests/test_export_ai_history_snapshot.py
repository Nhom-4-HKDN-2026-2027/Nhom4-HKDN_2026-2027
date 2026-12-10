import csv
from unittest.mock import Mock

import pytest

from retraining.ai_extended_history import EXTENDED_COLUMNS
from scripts import export_ai_history_snapshot as exporter


def write_history(tmp_path):
    rows = []
    for hour, attempts in ((1, 0), (2, 1)):
        rows.append(
            dict(
                zip(
                    EXTENDED_COLUMNS,
                    (
                        f"2015-11-01T0{hour}:00:00Z",
                        "Weekly",
                        "24",
                        "2",
                        "1",
                        "2",
                        str(attempts * 0.2),
                        str(attempts),
                        "0",
                        "test_90d",
                        "exec-1",
                        "run-1",
                        "90",
                        str(attempts),
                        "0",
                        str(attempts * 0.1),
                        str(attempts * 0.5),
                        str(attempts),
                    ),
                    strict=True,
                )
            )
        )
    path = tmp_path / "history.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=EXTENDED_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_selects_latest_validated_scenario(tmp_path):
    row = exporter.select_snapshot(
        write_history(tmp_path),
        experiment_id="test_90d",
        training_window_days=90,
        policy="Weekly",
        delay_hours=24,
    )
    assert row["training_attempts"] == "1"
    assert row["sim_time"] == "2015-11-01T02:00:00Z"


def test_missing_scenario_does_not_become_zero(tmp_path):
    with pytest.raises(ValueError, match="unavailable"):
        exporter.select_snapshot(
            write_history(tmp_path),
            experiment_id="test_90d",
            training_window_days=90,
            policy="Weekly",
            delay_hours=0,
        )


def test_dry_run_does_not_create_observer(tmp_path, monkeypatch):
    observer = Mock()
    monkeypatch.setattr(exporter, "AIReplaySnapshotMetrics", observer)
    exporter.main(
        [
            "--input",
            str(write_history(tmp_path)),
            "--experiment-id",
            "test_90d",
            "--training-window-days",
            "90",
            "--delay-hours",
            "24",
            "--policy",
            "Weekly",
            "--model-name",
            "pm25",
            "--dry-run",
        ]
    )
    observer.assert_not_called()


def test_dry_run_rejects_wrong_experiment(tmp_path):
    with pytest.raises(SystemExit) as error:
        exporter.main(
            [
                "--input",
                str(write_history(tmp_path)),
                "--experiment-id",
                "wrong",
                "--training-window-days",
                "90",
                "--delay-hours",
                "24",
                "--policy",
                "Weekly",
                "--model-name",
                "pm25",
                "--dry-run",
            ]
        )
    assert error.value.code == 2


def test_sdk_receives_real_gauges_and_context_without_network(tmp_path, monkeypatch):
    from opentelemetry.exporter.otlp.proto.grpc import metric_exporter
    from opentelemetry.sdk import metrics
    from opentelemetry.sdk.metrics import export

    reader = export.InMemoryMetricReader()
    provider = metrics.MeterProvider(metric_readers=[reader])
    captured = {}
    original_flush = provider.force_flush

    def flush(**kwargs):
        captured["data"] = reader.get_metrics_data()
        return original_flush(**kwargs)

    monkeypatch.setattr(provider, "force_flush", flush)
    monkeypatch.setattr(metrics, "MeterProvider", lambda **kwargs: provider)
    monkeypatch.setattr(export, "PeriodicExportingMetricReader", lambda *args, **kwargs: reader)
    monkeypatch.setattr(metric_exporter, "OTLPMetricExporter", Mock())
    monkeypatch.setattr(exporter.time, "sleep", Mock())
    exporter.main(
        [
            "--input",
            str(write_history(tmp_path)),
            "--experiment-id",
            "test_90d",
            "--training-window-days",
            "90",
            "--delay-hours",
            "24",
            "--policy",
            "Weekly",
            "--model-name",
            "pm25",
            "--hold-seconds",
            "0",
        ]
    )
    gauges = {
        metric.name: metric.data.data_points
        for resource in captured["data"].resource_metrics
        for scope in resource.scope_metrics
        for metric in scope.metrics
    }
    assert "ai_replay_initial_cpu" not in gauges
    point = gauges["ai_replay_update_fit_cpu"][0]
    assert point.value == 0.2
    assert point.attributes["experiment_id"] == "test_90d"
    assert point.attributes["delay_hours"] == 24
    outcomes = {
        point.attributes["outcome"]: point.value for point in gauges["ai_replay_update_outcomes"]
    }
    assert outcomes == {"accepted": 0, "rejected": 1, "failed": 0}
