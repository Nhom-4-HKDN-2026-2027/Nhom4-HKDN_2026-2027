from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from retraining import cli


@pytest.fixture
def mocked_cli(monkeypatch):
    provider = Mock()
    orchestrator = Mock()
    dispatcher = Mock()

    monkeypatch.setattr(cli, "load_dotenv", Mock())
    monkeypatch.setattr(cli, "MeterProvider", Mock(return_value=provider))
    monkeypatch.setattr(cli, "RetrainingOrchestrator", Mock(return_value=orchestrator))
    monkeypatch.setattr(cli, "DriftEventDispatcher", Mock(return_value=dispatcher))

    for name in (
        "OTLPMetricExporter",
        "PeriodicExportingMetricReader",
        "JsonlRunLogger",
        "TrainPyTrainer",
        "RetrainingMetrics",
        "TrainingMetrics",
        "MetricsRunLogger",
        "ObservedTrainer",
        "FeatureTableDataProvider",
        "MlflowRegisterModelRegistry",
        "VerifyChampionEvaluator",
        "HttpServingReloader",
        "FileCooldownStore",
    ):
        monkeypatch.setattr(cli, name, Mock())

    outcome = SimpleNamespace(
        run_id="test-run",
        status=cli.RunStatus.FAILED,
        promoted=False,
        candidate_version=None,
        champion_before=None,
        message="test outcome",
    )
    orchestrator.run.return_value = outcome
    dispatcher.dispatch_file.return_value = []
    return provider, orchestrator, dispatcher


def arguments(mode):
    args = [
        "--metrics-policy",
        "test_policy",
        "--as-of",
        "2016-01-01T00:00:00Z",
    ]
    if mode == "dispatcher":
        args.extend(["--drift-events-file", "unused-test-events.jsonl"])
    return args


@pytest.mark.parametrize("mode", ["single", "dispatcher"])
@pytest.mark.parametrize("raises", [False, True])
def test_metrics_cleanup_on_return_and_exception(mocked_cli, mode, raises):
    provider, orchestrator, dispatcher = mocked_cli
    action = dispatcher.dispatch_file if mode == "dispatcher" else orchestrator.run
    if raises:
        action.side_effect = RuntimeError("workflow failed")
        with pytest.raises(RuntimeError, match="workflow failed"):
            cli.main(arguments(mode))
    else:
        expected_exit = 0 if mode == "dispatcher" else 1
        assert cli.main(arguments(mode)) == expected_exit

    provider.force_flush.assert_called_once_with(timeout_millis=15000)
    provider.shutdown.assert_called_once_with(timeout_millis=15000)

    if mode == "dispatcher":
        dispatcher.dispatch_file.assert_called_once_with("unused-test-events.jsonl")
        orchestrator.run.assert_not_called()


@pytest.mark.parametrize("mode", ["single", "dispatcher"])
def test_shutdown_still_runs_when_flush_raises(mocked_cli, mode):
    provider, _, _ = mocked_cli
    provider.force_flush.side_effect = RuntimeError("flush failed")

    with pytest.raises(RuntimeError, match="flush failed"):
        cli.main(arguments(mode))

    provider.shutdown.assert_called_once_with(timeout_millis=15000)


def test_parser_keeps_metrics_and_dispatcher_arguments():
    args = cli.build_parser().parse_args(
        [
            "--metrics-policy",
            "weekly",
            "--drift-events-file",
            "events.jsonl",
            "--drift-state-file",
            "processed.json",
        ]
    )
    assert args.metrics_policy == "weekly"
    assert args.drift_events_file == "events.jsonl"
    assert args.drift_state_file == "processed.json"
