import io
import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from retraining.adapters import FeatureTableDataProvider, HttpServingReloader
from retraining.cli import _parse_utc, build_parser
from retraining.config import RetrainingConfig
from retraining.cooldown import FileCooldownStore, InMemoryCooldownStore
from retraining.dispatcher import DriftEventDispatcher
from retraining.evaluator import VerifyChampionEvaluator
from retraining.orchestrator import RetrainingOrchestrator
from retraining.registry import MlflowRegisterModelRegistry
from retraining.trainer import TrainPyTrainer
from retraining.types import (
    EvaluationResult,
    RegisteredCandidate,
    RetrainingRequest,
    RunStatus,
    TrainingArtifact,
    TriggerType,
)

NOW = datetime(2026, 11, 30, 3, 0, tzinfo=timezone.utc)


class FakeDataProvider:
    def __init__(self) -> None:
        self.calls = 0

    def load_training_data(self, *, config, as_of):  # noqa: ANN001
        self.calls += 1
        return ["prepared-dataset"]


class FakeTrainer:
    def __init__(self, *, fail: bool = False) -> None:
        self.fail = fail
        self.calls = 0

    def train(self, dataset, *, config, request):  # noqa: ANN001
        self.calls += 1
        if self.fail:
            raise RuntimeError("training error")
        return TrainingArtifact(run_id="train-run-001", model_uri="runs:/train-run-001/model")


class FakeRegistry:
    def __init__(self, champion: str | None = "1") -> None:
        self.champion = champion
        self.registered: list[RegisteredCandidate] = []
        self.promoted: list[str] = []
        self.restored: list[str | None] = []

    def get_champion_version(self, *, model_name, alias):  # noqa: ANN001
        return self.champion

    def register_candidate(self, artifact, *, config):  # noqa: ANN001
        candidate = RegisteredCandidate(version="2", run_id=artifact.run_id)
        self.registered.append(candidate)
        return candidate

    def promote(self, *, model_name, alias, version):  # noqa: ANN001
        self.champion = version
        self.promoted.append(version)

    def restore_alias(self, *, model_name, alias, previous_version):  # noqa: ANN001
        self.champion = previous_version
        self.restored.append(previous_version)


class FakeEvaluator:
    def __init__(self, *, accepted: bool = True) -> None:
        self.accepted = accepted

    def evaluate(self, candidate, *, champion_version, config):  # noqa: ANN001
        return EvaluationResult(
            accepted=self.accepted,
            summary="accepted" if self.accepted else "MAE/RMSE gates failed",
            metrics={"mae": 10.0, "rmse": 15.0},
            checks={"schema": True, "latency": True},
        )


class FakeServing:
    def __init__(self, *, returned_version: str = "2") -> None:
        self.returned_version = returned_version
        self.calls: list[str] = []

    def reload(self, *, expected_version: str) -> str:
        self.calls.append(expected_version)
        return self.returned_version


class FakeRunLogger:
    def __init__(self) -> None:
        self.records = []

    def record(self, record) -> None:  # noqa: ANN001
        self.records.append(record)


class FakeAlerter:
    def __init__(self) -> None:
        self.messages: list[str] = []

    def notify_failure(self, *, run_id: str, message: str) -> None:
        self.messages.append(message)


class FakeClock:
    def __init__(self) -> None:
        self.current = NOW

    def __call__(self) -> datetime:
        result = self.current
        self.current += timedelta(milliseconds=1)
        return result


class FakeCpuClock:
    def __init__(self) -> None:
        self.current = 100.0

    def __call__(self) -> float:
        self.current += 0.25
        return self.current


@pytest.fixture
def dependencies():  # noqa: ANN201
    data = FakeDataProvider()
    trainer = FakeTrainer()
    registry = FakeRegistry()
    evaluator = FakeEvaluator()
    serving = FakeServing()
    run_logger = FakeRunLogger()
    alerter = FakeAlerter()
    orchestrator = RetrainingOrchestrator(
        config=RetrainingConfig(),
        data_provider=data,
        trainer=trainer,
        registry=registry,
        evaluator=evaluator,
        serving=serving,
        cooldown_store=InMemoryCooldownStore(),
        run_logger=run_logger,
        alerter=alerter,
        clock=FakeClock(),
        cpu_clock=FakeCpuClock(),
    )
    return {
        "orchestrator": orchestrator,
        "data": data,
        "trainer": trainer,
        "registry": registry,
        "evaluator": evaluator,
        "serving": serving,
        "run_logger": run_logger,
        "alerter": alerter,
    }


def test_scheduled_run_promotes_and_reloads(dependencies):  # noqa: ANN001
    outcome = dependencies["orchestrator"].run(
        RetrainingRequest(trigger_type=TriggerType.SCHEDULED)
    )

    assert outcome.status is RunStatus.SUCCEEDED
    assert outcome.promoted is True
    assert outcome.candidate_version == "2"
    assert dependencies["registry"].promoted == ["2"]
    assert dependencies["serving"].calls == ["2"]
    assert dependencies["run_logger"].records[0].promoted is True


def test_candidate_rejected_does_not_change_champion(dependencies):  # noqa: ANN001
    dependencies["evaluator"].accepted = False

    outcome = dependencies["orchestrator"].run(
        RetrainingRequest(trigger_type=TriggerType.SCHEDULED)
    )

    assert outcome.status is RunStatus.REJECTED
    assert outcome.promoted is False
    assert dependencies["registry"].champion == "1"
    assert dependencies["registry"].promoted == []
    assert dependencies["serving"].calls == []


def test_drift_event_without_trigger_is_skipped(dependencies):  # noqa: ANN001
    outcome = dependencies["orchestrator"].run(
        RetrainingRequest(
            trigger_type=TriggerType.DRIFT,
            trigger_retraining=False,
            event_id="event-001",
        )
    )

    assert outcome.status is RunStatus.SKIPPED
    assert dependencies["data"].calls == 0
    assert dependencies["run_logger"].records[0].status == "skipped"


def test_drift_cooldown_blocks_second_run(dependencies):  # noqa: ANN001
    request = RetrainingRequest(
        trigger_type=TriggerType.DRIFT,
        trigger_retraining=True,
        event_id="event-002",
    )
    first = dependencies["orchestrator"].run(request)
    second = dependencies["orchestrator"].run(request)

    assert first.status is RunStatus.SUCCEEDED
    assert second.status is RunStatus.SKIPPED
    assert dependencies["data"].calls == 1


def test_training_failure_keeps_champion_and_sends_alert(dependencies):  # noqa: ANN001
    dependencies["trainer"].fail = True

    outcome = dependencies["orchestrator"].run(
        RetrainingRequest(trigger_type=TriggerType.SCHEDULED)
    )

    assert outcome.status is RunStatus.FAILED
    assert dependencies["registry"].champion == "1"
    assert dependencies["registry"].promoted == []
    assert len(dependencies["alerter"].messages) == 1
    assert dependencies["run_logger"].records[0].error is not None


def test_unexpected_serving_version_restores_previous_champion(dependencies):  # noqa: ANN001
    dependencies["serving"].returned_version = "unexpected"

    outcome = dependencies["orchestrator"].run(
        RetrainingRequest(trigger_type=TriggerType.SCHEDULED)
    )

    assert outcome.status is RunStatus.FAILED
    assert outcome.promoted is False
    assert dependencies["registry"].champion == "1"
    assert dependencies["registry"].restored == ["1"]
    assert dependencies["serving"].calls == ["2", "1"]


def test_in_memory_cooldown_store_requires_aware_time():
    cooldown = InMemoryCooldownStore()
    naive_time = datetime(2026, 11, 30, 3, 0)

    with pytest.raises(ValueError, match="timezone-aware"):
        cooldown.try_acquire(now=naive_time, cooldown=timedelta(hours=24))


def test_jsonl_logger_writes_run_record(tmp_path: Path):
    from retraining.run_logger import JsonlRunLogger
    from retraining.types import RetrainingRunRecord

    started = NOW
    logger = JsonlRunLogger(tmp_path / "logs" / "runs.jsonl")
    record = RetrainingRunRecord(
        run_id="run-001",
        trigger_type="scheduled",
        requested_at=started,
        started_at=started,
        finished_at=started + timedelta(seconds=1),
        cpu_seconds=0.3,
        status="succeeded",
        promoted=True,
        candidate_version="2",
        champion_before="1",
    )

    logger.record(record)

    content = (tmp_path / "logs" / "runs.jsonl").read_text(encoding="utf-8")
    assert '"promoted": true' in content
    assert '"cpu_seconds": 0.3' in content
    assert '"candidate_version": "2"' in content


def test_file_cooldown_store_persists_across_restarts(tmp_path: Path):
    cooldown_file = tmp_path / "cooldown.json"
    cooldown = timedelta(hours=24)

    store_first = FileCooldownStore(cooldown_file)
    assert store_first.try_acquire(now=NOW, cooldown=cooldown) is True

    # Simulate process restart with a fresh FileCooldownStore instance
    store_restarted = FileCooldownStore(cooldown_file)
    assert store_restarted.try_acquire(now=NOW + timedelta(hours=23), cooldown=cooldown) is False
    assert store_restarted.try_acquire(now=NOW + timedelta(hours=24), cooldown=cooldown) is True


def test_verify_champion_evaluator_delegates_to_script():
    calls: list[list[str]] = []

    def fake_runner(cmd, **kwargs):  # noqa: ANN001, ANN003
        calls.append(cmd)
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="PASS", stderr="")

    evaluator = VerifyChampionEvaluator(runner=fake_runner)
    result = evaluator.evaluate(
        RegisteredCandidate(version="2", run_id="run-2"),
        champion_version="1",
        config=RetrainingConfig(),
    )

    assert result.accepted is True
    assert result.checks == {"verify_champion": True}
    assert any("verify_champion.py" in arg for arg in calls[0])
    assert "--candidate-version" in calls[0]
    assert "--require-same-week" in calls[0]
    assert "--promote" not in calls[0]


def test_verify_champion_evaluator_rejects_on_nonzero_exit():
    def fake_runner(cmd, **kwargs):  # noqa: ANN001, ANN003
        return subprocess.CompletedProcess(args=cmd, returncode=1, stdout="FAIL", stderr="")

    evaluator = VerifyChampionEvaluator(runner=fake_runner)
    result = evaluator.evaluate(
        RegisteredCandidate(version="2", run_id="run-2"),
        champion_version="1",
        config=RetrainingConfig(),
    )

    assert result.accepted is False
    assert result.checks == {"verify_champion": False}


def test_config_allows_zero_label_delay_hours():
    cfg = RetrainingConfig(label_delay_hours=0)
    assert cfg.label_delay_hours == 0

    with pytest.raises(ValueError, match="label_delay_hours"):
        RetrainingConfig(label_delay_hours=-1)


def test_train_py_trainer_builds_config_and_returns_artifact():
    captured: dict = {}

    def fake_train_model(dataset, train_config):  # noqa: ANN001
        captured["dataset"] = dataset
        captured["config"] = train_config
        return {
            "run_id": "run-abc-123",
            "model_uri": "models:/m-999",
            "metrics": {
                "mae": 10.5,
                "rmse": 20.1,
                "persistence_mae": 9.8,
                "persistence_rmse": 19.0,
            },
            "params": {"n_estimators": 300},
        }

    trainer = TrainPyTrainer(
        tracking_uri="http://localhost:5000",
        env={"MLFLOW_S3_ENDPOINT_URL": "http://localhost:9000"},
        train_fn=fake_train_model,
    )
    cfg = RetrainingConfig(label_delay_hours=0, validation_window_days=7, training_window_days=90)
    req = RetrainingRequest(trigger_type=TriggerType.SCHEDULED, requested_at=NOW)

    artifact = trainer.train({"rows": 100}, config=cfg, request=req)

    assert artifact.run_id == "run-abc-123"
    assert artifact.model_uri == "models:/m-999"
    assert captured["config"]["publish"] is True
    assert captured["config"]["tracking_uri"] == "http://localhost:5000"
    assert captured["config"]["validation_end"] == NOW.isoformat()
    assert captured["config"]["validation_start"] == (NOW - timedelta(days=7)).isoformat()


def test_mlflow_register_model_registry_passes_env_and_parses_version():
    captured: dict = {}

    def fake_runner(cmd, **kwargs):  # noqa: ANN001, ANN003
        captured["cmd"] = cmd
        captured["env"] = kwargs.get("env", {})
        return subprocess.CompletedProcess(
            args=cmd,
            returncode=0,
            stdout="[✓] Đã đăng ký thành công Candidate: pm25_forecasting Version 7 (Run ID liên kết: run-abc-123)\n",
            stderr="",
        )

    registry = MlflowRegisterModelRegistry(
        tracking_uri="http://localhost:5000",
        env={
            "MLFLOW_S3_ENDPOINT_URL": "http://localhost:9000",
            "AWS_ACCESS_KEY_ID": "minioadmin",
            "AWS_SECRET_ACCESS_KEY": "minioadmin123",
        },
        runner=fake_runner,
    )
    candidate = registry.register_candidate(
        TrainingArtifact(run_id="run-abc-123", model_uri="models:/m-999"),
        config=RetrainingConfig(),
    )

    assert candidate.version == "7"
    assert candidate.run_id == "run-abc-123"
    assert "--no-alias" in captured["cmd"]
    assert "--run-id" in captured["cmd"]
    assert "--model-uri" in captured["cmd"]
    assert captured["env"]["MLFLOW_TRACKING_URI"] == "http://localhost:5000"
    assert captured["env"]["MLFLOW_S3_ENDPOINT_URL"] == "http://localhost:9000"
    assert captured["env"]["AWS_ACCESS_KEY_ID"] == "minioadmin"
    assert captured["env"]["RUN_ID"] == "run-abc-123"
    assert captured["env"]["MODEL_URI"] == "models:/m-999"


def test_mlflow_register_model_registry_get_champion_version_only_swallows_not_found():
    from mlflow.exceptions import MlflowException
    from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.side_effect = MlflowException(
        "Registered Model not found", error_code=RESOURCE_DOES_NOT_EXIST
    )
    registry = MlflowRegisterModelRegistry(client=mock_client)
    assert registry.get_champion_version(model_name="pm25_forecasting", alias="champion") is None

    mock_client.get_model_version_by_alias.side_effect = ConnectionError("MLflow down")
    with pytest.raises(ConnectionError):
        registry.get_champion_version(model_name="pm25_forecasting", alias="champion")


def test_feature_table_data_provider_reads_local_csv_and_s3(tmp_path: Path):
    csv_path = tmp_path / "features.csv"
    csv_path.write_text("station_id,pm25_ug_m3\ns1,42.5\n", encoding="utf-8")

    local_provider = FeatureTableDataProvider(csv_path)
    df = local_provider.load_training_data(config=RetrainingConfig(), as_of=NOW)
    assert list(df["station_id"]) == ["s1"]
    assert list(df["pm25_ug_m3"]) == [42.5]

    seen_uris: list[str] = []

    def fake_s3_loader(uri: str) -> pd.DataFrame:
        seen_uris.append(uri)
        return pd.DataFrame({"station_id": ["s2"], "pm25_ug_m3": [15.0]})

    s3_provider = FeatureTableDataProvider("s3://features/beijing/", s3_loader=fake_s3_loader)
    s3_df = s3_provider.load_training_data(config=RetrainingConfig(), as_of=NOW)
    assert seen_uris == ["s3://features/beijing/"]
    assert list(s3_df["station_id"]) == ["s2"]


def test_http_serving_reloader_posts_and_parses_version():
    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):  # noqa: ANN001
            return False

        def read(self) -> bytes:
            return json.dumps({"status": "reloaded", "model_version": "5"}).encode("utf-8")

    captured: dict = {}

    def fake_urlopen(req, timeout=15.0):  # noqa: ANN001
        captured["url"] = req.full_url
        captured["method"] = req.get_method()
        captured["timeout"] = timeout
        return FakeResponse()

    reloader = HttpServingReloader("http://localhost:8000/", urlopen_fn=fake_urlopen)
    version = reloader.reload(expected_version="5")

    assert version == "5"
    assert captured["url"] == "http://localhost:8000/reload"
    assert captured["method"] == "POST"


def test_cli_parser_and_parse_utc():
    args = build_parser().parse_args(
        ["--input", "s3://features/beijing/", "--trigger", "drift", "--trigger-retraining"]
    )
    assert args.input == "s3://features/beijing/"
    assert args.trigger == "drift"
    assert args.trigger_retraining is True
    assert args.label_delay_hours == 0

    dt = _parse_utc("2016-06-01T00:00:00Z")
    assert dt == datetime(2016, 6, 1, 0, 0, tzinfo=timezone.utc)
    assert isinstance(io.StringIO(), io.StringIO)


def test_retraining_request_from_watchdog_drift_event():
    from watchdog.evaluators import build_drift_event

    payload = build_drift_event(
        model_name="pm25_forecasting",
        model_version="1",
        event_timestamp=NOW,
        sample_index=42,
    )
    req = RetrainingRequest.from_drift_event(payload)

    assert req.trigger_type is TriggerType.DRIFT
    assert req.requested_at == NOW
    assert req.event_id == payload["event_id"]
    assert req.trigger_retraining is True


def test_drift_event_dispatcher_end_to_end_with_watchdog(tmp_path: Path, dependencies):  # noqa: ANN001
    from watchdog.evaluators import build_drift_event

    events_file = tmp_path / "drift_events.jsonl"
    state_file = tmp_path / "processed_drift_events.json"
    cooldown_file = tmp_path / "retraining_cooldown.json"

    event_skip = build_drift_event(
        model_name="pm25_forecasting",
        model_version="1",
        event_timestamp=NOW,
        sample_index=10,
    )
    event_skip["trigger_retraining"] = False

    event_promote = build_drift_event(
        model_name="pm25_forecasting",
        model_version="1",
        event_timestamp=NOW + timedelta(hours=1),
        sample_index=11,
    )

    event_cooldown = build_drift_event(
        model_name="pm25_forecasting",
        model_version="2",
        event_timestamp=NOW + timedelta(hours=3),
        sample_index=12,
    )

    events_file.write_text(
        "\n".join(json.dumps(ev) for ev in (event_skip, event_promote, event_cooldown)) + "\n",
        encoding="utf-8",
    )

    orchestrator = RetrainingOrchestrator(
        config=RetrainingConfig(),
        data_provider=dependencies["data"],
        trainer=dependencies["trainer"],
        registry=dependencies["registry"],
        evaluator=dependencies["evaluator"],
        serving=dependencies["serving"],
        cooldown_store=FileCooldownStore(cooldown_file),
        run_logger=dependencies["run_logger"],
        alerter=dependencies["alerter"],
        clock=FakeClock(),
        cpu_clock=FakeCpuClock(),
    )
    dispatcher = DriftEventDispatcher(orchestrator, state_file=state_file)

    outcomes = dispatcher.dispatch_file(events_file)
    assert [o.status for o in outcomes] == [
        RunStatus.SKIPPED,
        RunStatus.SUCCEEDED,
        RunStatus.SKIPPED,
    ]
    assert outcomes[1].promoted is True
    assert dependencies["trainer"].calls == 1
    assert dependencies["serving"].calls == ["2"]

    # Second run on the same drift_events.jsonl skips already processed event IDs
    second_outcomes = dispatcher.dispatch_file(events_file)
    assert second_outcomes == []
    assert dependencies["trainer"].calls == 1


def test_retraining_request_from_drift_event_requires_timestamp():
    with pytest.raises(ValueError, match="requested_at"):
        RetrainingRequest.from_drift_event({"event_id": "evt-1", "trigger_retraining": True})

    with pytest.raises(ValueError, match="requested_at"):
        RetrainingRequest.from_drift_event(
            {"event_id": "evt-2", "timestamp": "   ", "trigger_retraining": True}
        )


def test_retraining_config_defaults_to_365_day_window():
    cfg = RetrainingConfig()
    assert cfg.training_window_days == 365
    args = build_parser().parse_args([])
    assert args.training_window_days == 365


def test_retraining_request_from_drift_event_v1_payload():
    payload = {
        "schema_version": "drift_event/1.0",
        "event_id": "beijing:ks_harmonic_neff:w0149",
        "dataset": "Beijing",
        "detector": "ks_harmonic_neff",
        "window": {
            "index": 149,
            "start_idx": 25032,
            "end_idx": 25752,
            "start_time": "2016-01-08T00:00:00",
            "end_time": "2016-02-06T23:00:00",
        },
        "detected_at": {"idx": 25752, "time": "2016-02-06T23:00:00"},
        "retrain": {"trigger": True, "suppressed_by": None, "cooldown_windows": 4},
    }
    req = RetrainingRequest.from_drift_event(payload)
    assert req.trigger_type is TriggerType.DRIFT
    assert req.event_id == "beijing:ks_harmonic_neff:w0149"
    assert req.requested_at == datetime(2016, 2, 6, 23, 0, tzinfo=timezone.utc)
    assert req.trigger_retraining is True

    suppressed_payload = {
        **payload,
        "event_id": "beijing:ks_harmonic_neff:w0150",
        "retrain": {"trigger": False, "suppressed_by": "same_episode", "cooldown_windows": 4},
    }
    suppressed = RetrainingRequest.from_drift_event(suppressed_payload)
    assert suppressed.trigger_retraining is False

    missing_trigger = {k: v for k, v in payload.items() if k != "retrain"}
    with pytest.raises(ValueError, match=r"retrain\.trigger"):
        RetrainingRequest.from_drift_event(missing_trigger)


def test_drift_event_dispatcher_reads_json_array_of_v1_events(tmp_path: Path, dependencies):  # noqa: ANN001
    events_file = tmp_path / "drift_events_beijing.json"
    state_file = tmp_path / "processed_drift_events.json"
    cooldown_file = tmp_path / "retraining_cooldown.json"

    events = [
        {
            "schema_version": "drift_event/1.0",
            "event_id": "beijing:ks_harmonic_neff:w0149",
            "detected_at": {"idx": 25752, "time": "2016-02-06T23:00:00"},
            "retrain": {"trigger": True, "suppressed_by": None, "cooldown_windows": 4},
        },
        {
            "schema_version": "drift_event/1.0",
            "event_id": "beijing:ks_harmonic_neff:w0150",
            "detected_at": {"idx": 25920, "time": "2016-02-13T23:00:00"},
            "retrain": {"trigger": False, "suppressed_by": "same_episode", "cooldown_windows": 4},
        },
    ]
    events_file.write_text(json.dumps(events), encoding="utf-8")

    orchestrator = RetrainingOrchestrator(
        config=RetrainingConfig(),
        data_provider=dependencies["data"],
        trainer=dependencies["trainer"],
        registry=dependencies["registry"],
        evaluator=dependencies["evaluator"],
        serving=dependencies["serving"],
        cooldown_store=FileCooldownStore(cooldown_file),
        run_logger=dependencies["run_logger"],
        alerter=dependencies["alerter"],
        clock=FakeClock(),
        cpu_clock=FakeCpuClock(),
    )
    dispatcher = DriftEventDispatcher(orchestrator, state_file=state_file)

    outcomes = dispatcher.dispatch_file(events_file)
    assert [o.status for o in outcomes] == [RunStatus.SUCCEEDED, RunStatus.SKIPPED]
    assert outcomes[0].promoted is True
    assert dependencies["trainer"].calls == 1
