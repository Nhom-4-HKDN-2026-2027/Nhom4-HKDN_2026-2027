"""Unit tests for N-week validation gate (1, 2, 4 weeks) and delay non-leakage."""

from __future__ import annotations

import subprocess
from datetime import UTC, datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import RESOURCE_DOES_NOT_EXIST

from models.train import FEATURES, split_training_data
from models.update_policies.adapters import StreamSample, to_training_example
from models.update_policies.beijing import BeijingTrainer
from models.update_policies.policies import NoUpdatePolicy
from models.update_policies.replay import ReplayConfig, run_replay, select_windows
from retraining.cli import build_parser as build_retraining_parser
from retraining.config import RetrainingConfig
from retraining.evaluator import VerifyChampionEvaluator
from retraining.trainer import TrainPyTrainer
from retraining.types import RegisteredCandidate, RetrainingRequest, TriggerType
from scripts.verify_champion import (
    HANDOFF_ARTIFACT_DIR,
    HANDOFF_INPUTS_FILE,
    HANDOFF_PREDICTIONS_FILE,
    verify_and_promote,
)
from scripts.verify_champion import (
    build_parser as build_verify_parser,
)


def _make_beijing_samples(
    *,
    start: datetime,
    hours: int,
    label_delay_hours: int,
    stations: tuple[str, ...] = ("Aotizhongxin",),
) -> tuple[StreamSample, ...]:
    """Create contiguous synthetic Beijing StreamSamples with exact delay semantics."""
    samples: list[StreamSample] = []
    for hour_idx in range(hours):
        forecast_at = start + timedelta(hours=hour_idx)
        target_at = forecast_at + timedelta(hours=1)
        label_available_at = target_at + timedelta(hours=label_delay_hours)
        for st_idx, station in enumerate(stations):
            pm25 = 40.0 + float((hour_idx + st_idx * 3) % 25)
            actual = 41.0 + float((hour_idx + 1 + st_idx * 3) % 25)
            features = (
                station,
                pm25,
                max(0.0, pm25 - 1.0),
                max(0.0, pm25 - 2.0),
                max(0.0, pm25 - 3.0),
                forecast_at.hour,
                forecast_at.weekday(),
                forecast_at.month,
                18.5,
                55.0,
                2.4,
                180.0,
                0.0,
            )
            samples.append(
                StreamSample(
                    sample_id=f"{station}:{target_at.isoformat()}",
                    forecast_at=forecast_at,
                    label_available_at=label_available_at,
                    features=features,
                    actual=actual,
                    baseline=pm25,
                )
            )
    return tuple(samples)


def _make_feature_frame(start: datetime, hours: int) -> pd.DataFrame:
    rows = []
    for hour_idx in range(hours):
        event_time = start + timedelta(hours=hour_idx)
        target_time = event_time + timedelta(hours=1)
        pm25 = 50.0 + float(hour_idx % 20)
        rows.append(
            {
                "station_id": "Aotizhongxin",
                "event_time": event_time,
                "target_time": target_time,
                "pm25_ug_m3": pm25,
                "pm25_lag_1h": pm25,
                "pm25_lag_3h": pm25,
                "pm25_lag_24h": pm25,
                "hour": event_time.hour,
                "weekday": event_time.weekday(),
                "month": event_time.month,
                "temperature_c": 20.0,
                "relative_humidity_pct": 50.0,
                "wind_speed_m_s": 2.0,
                "wind_direction_deg": 90.0,
                "precipitation_mm": 0.0,
                "target": pm25 + 1.0,
            }
        )
    return pd.DataFrame(rows)


def _make_handoff_dir(
    tmp_path: Path,
    *,
    start: datetime,
    days: int,
    actual_value: float = 50.0,
) -> Path:
    handoff_dir = tmp_path / HANDOFF_ARTIFACT_DIR
    handoff_dir.mkdir(parents=True, exist_ok=True)
    timestamps = [start + timedelta(hours=h) for h in range(days * 24)]
    inputs = pd.DataFrame(
        {
            "station_id": ["Aotizhongxin"] * len(timestamps),
            "pm25_ug_m3": [actual_value + 10.0] * len(timestamps),
            "pm25_lag_1h": [actual_value] * len(timestamps),
            "pm25_lag_3h": [actual_value] * len(timestamps),
            "pm25_lag_24h": [actual_value] * len(timestamps),
            "hour": [ts.hour for ts in timestamps],
            "weekday": [ts.weekday() for ts in timestamps],
            "month": [ts.month for ts in timestamps],
            "temperature_c": [20.0] * len(timestamps),
            "relative_humidity_pct": [50.0] * len(timestamps),
            "wind_speed_m_s": [2.0] * len(timestamps),
            "wind_direction_deg": [180.0] * len(timestamps),
            "precipitation_mm": [0.0] * len(timestamps),
        }
    )[FEATURES]
    preds = pd.DataFrame(
        {
            "station_id": ["Aotizhongxin"] * len(timestamps),
            "target_time": [ts.isoformat() for ts in timestamps],
            "target": [actual_value] * len(timestamps),
            "prediction": [actual_value + 1.0] * len(timestamps),
            "persistence_prediction": [actual_value + 10.0] * len(timestamps),
        }
    )
    inputs.to_parquet(handoff_dir / HANDOFF_INPUTS_FILE, index=False)
    preds.to_csv(handoff_dir / HANDOFF_PREDICTIONS_FILE, index=False)
    return handoff_dir


def _make_mock_run(metrics: dict[str, float], params: dict[str, str] | None = None):
    return SimpleNamespace(
        data=SimpleNamespace(metrics=metrics, params=params or {}),
        info=SimpleNamespace(start_time=1_700_000_000_000),
    )


def _make_mock_model_version(version: str, run_id: str):
    return SimpleNamespace(
        version=version,
        run_id=run_id,
        creation_timestamp=1_700_000_000_000,
        tags={},
    )


# ---------------------------------------------------------------------------
# 1. ReplayConfig & RetrainingConfig N-week configuration and compatibility
# ---------------------------------------------------------------------------


def test_replay_config_defaults_and_legacy_days():
    default_cfg = ReplayConfig()
    assert default_cfg.validation_window_days == 7
    assert default_cfg.validation_window_weeks is None

    legacy_cfg = ReplayConfig(validation_window_days=1)
    assert legacy_cfg.validation_window_days == 1
    assert legacy_cfg.validation_window_weeks is None


@pytest.mark.parametrize(("weeks", "expected_days"), [(1, 7), (2, 14), (4, 28)])
def test_replay_config_supported_weeks(weeks: int, expected_days: int):
    cfg = ReplayConfig(validation_window_weeks=weeks)
    assert cfg.validation_window_weeks == weeks
    assert cfg.validation_window_days == expected_days

    matching = ReplayConfig(validation_window_weeks=weeks, validation_window_days=expected_days)
    assert matching.validation_window_days == expected_days


@pytest.mark.parametrize("bad_weeks", [0, -1, 3, 5, True, 2.0])
def test_replay_config_rejects_invalid_weeks(bad_weeks):
    with pytest.raises(ValueError, match="validation window weeks"):
        ReplayConfig(validation_window_weeks=bad_weeks)


def test_replay_config_rejects_conflicting_weeks_and_days():
    with pytest.raises(ValueError, match="Conflicting"):
        ReplayConfig(validation_window_weeks=2, validation_window_days=7)


def test_retraining_config_defaults_weeks_and_validation():
    default_cfg = RetrainingConfig()
    assert default_cfg.validation_window_days == 7
    assert default_cfg.validation_window_weeks is None

    for weeks, expected_days in ((1, 7), (2, 14), (4, 28)):
        cfg = RetrainingConfig(validation_window_weeks=weeks)
        assert cfg.validation_window_days == expected_days
        assert cfg.validation_window_weeks == weeks

    for bad_weeks in (0, 3, 6, -2, True):
        with pytest.raises(ValueError, match="validation_window_weeks"):
            RetrainingConfig(validation_window_weeks=bad_weeks)

    with pytest.raises(ValueError, match="Conflicting"):
        RetrainingConfig(validation_window_weeks=4, validation_window_days=7)


# ---------------------------------------------------------------------------
# 2. Replay select_windows + BeijingTrainer: N weeks x (0h, 24h, 72h) delay
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weeks", [1, 2, 4])
@pytest.mark.parametrize("delay_hours", [0, 24, 72])
def test_select_windows_n_weeks_with_delay_has_zero_future_leakage(
    weeks: int,
    delay_hours: int,
):
    train_days = 7
    val_days = weeks * 7
    start = datetime(2016, 1, 1, 0, 0, tzinfo=UTC)
    # Build enough history plus 5 extra future days beyond decision_at
    total_hours = (train_days + val_days + 10) * 24
    samples = _make_beijing_samples(
        start=start,
        hours=total_hours,
        label_delay_hours=delay_hours,
    )
    decision_at = start + timedelta(days=train_days + val_days + 5)

    config = ReplayConfig(
        training_window_days=train_days,
        validation_window_weeks=weeks,
        min_training_samples=24,
        min_validation_samples=24,
        beijing_label_delay_hours=delay_hours,
    )

    train, validation = select_windows(
        samples,
        decision_at,
        config,
        time_axis="label_available_at",
    )

    assert len(train) == train_days * 24
    assert len(validation) == val_days * 24

    # Strict non-leakage: no sample in train or validation has label_available_at > decision_at
    assert all(s.label_available_at <= decision_at for s in train)
    assert all(s.label_available_at <= decision_at for s in validation)

    # Latest target_time must respect delay: target_time <= decision_at - delay
    max_target_time = max(s.forecast_at + timedelta(hours=1) for s in validation)
    assert max_target_time == decision_at - timedelta(hours=delay_hours)

    # Strictly disjoint windows
    assert not ({s.sample_id for s in train} & {s.sample_id for s in validation})
    assert max(s.label_available_at for s in train) < min(s.label_available_at for s in validation)


@pytest.mark.parametrize("weeks", [1, 2, 4])
@pytest.mark.parametrize("delay_hours", [0, 24, 72])
def test_beijing_trainer_fit_with_validation_supports_n_weeks_and_delays(
    weeks: int,
    delay_hours: int,
):
    train_days = 3
    val_days = weeks * 7
    start = datetime(2016, 2, 1, 0, 0, tzinfo=UTC)
    total_hours = (train_days + val_days + 6) * 24
    samples = _make_beijing_samples(
        start=start,
        hours=total_hours,
        label_delay_hours=delay_hours,
    )
    decision_at = start + timedelta(days=train_days + val_days + 4)

    config = ReplayConfig(
        training_window_days=train_days,
        validation_window_weeks=weeks,
        min_training_samples=24,
        min_validation_samples=24,
        beijing_label_delay_hours=delay_hours,
    )
    train, validation = select_windows(
        samples,
        decision_at,
        config,
        time_axis="label_available_at",
    )

    adapter = BeijingTrainer()
    model = adapter.fit_with_validation(
        tuple(to_training_example(s, decision_at) for s in train),
        tuple(to_training_example(s, decision_at) for s in validation),
        decision_at=decision_at,
        training_window_days=config.training_window_days,
        validation_window_days=config.validation_window_days,
        min_training_samples=config.min_training_samples,
    )

    preds = adapter.predict(model, tuple(s.features for s in validation[:5]))
    assert len(preds) == 5
    assert all(p >= 0.0 for p in preds)


def test_select_windows_excludes_champion_training_ids_on_multi_week_window():
    """Verify exact behavior when weekly Champion training overlaps a 4-week validation window."""
    start = datetime(2016, 1, 1, 0, 0, tzinfo=UTC)
    samples = _make_beijing_samples(start=start, hours=90 * 24, label_delay_hours=24)

    prev_decision = start + timedelta(days=50)
    prev_cfg = ReplayConfig(
        training_window_days=14,
        validation_window_weeks=1,
        min_training_samples=24,
        min_validation_samples=24,
        beijing_label_delay_hours=24,
    )
    prev_train, _ = select_windows(samples, prev_decision, prev_cfg, time_axis="label_available_at")
    champion_training_ids = frozenset(s.sample_id for s in prev_train)

    # 7 days later, evaluate with a 4-week validation window
    curr_decision = prev_decision + timedelta(days=7)
    curr_cfg = ReplayConfig(
        training_window_days=14,
        validation_window_weeks=4,
        min_training_samples=24,
        min_validation_samples=24,
        beijing_label_delay_hours=24,
    )
    _, curr_val = select_windows(
        samples,
        curr_decision,
        curr_cfg,
        champion_training_ids=champion_training_ids,
        time_axis="label_available_at",
    )

    # None of Champion's training samples may leak into Candidate's validation set
    assert not ({s.sample_id for s in curr_val} & champion_training_ids)
    # 14 days of previous Champion training fell inside the 28-day window -> 14 days remain
    assert len(curr_val) == 14 * 24


# ---------------------------------------------------------------------------
# 3. Retraining CLI, TrainPyTrainer, and VerifyChampionEvaluator
# ---------------------------------------------------------------------------


def test_retraining_cli_validation_window_weeks_and_mutual_exclusion():
    parser = build_retraining_parser()

    default_args = parser.parse_args([])
    default_cfg = RetrainingConfig(
        validation_window_days=default_args.validation_window_days,
        validation_window_weeks=default_args.validation_window_weeks,
    )
    assert default_cfg.validation_window_days == 7

    for weeks in (1, 2, 4):
        args = parser.parse_args(["--validation-window-weeks", str(weeks)])
        cfg = RetrainingConfig(
            validation_window_days=args.validation_window_days,
            validation_window_weeks=args.validation_window_weeks,
        )
        assert cfg.validation_window_days == weeks * 7
        assert cfg.validation_window_weeks == weeks

    legacy_args = parser.parse_args(["--validation-window-days", "14"])
    legacy_cfg = RetrainingConfig(
        validation_window_days=legacy_args.validation_window_days,
        validation_window_weeks=legacy_args.validation_window_weeks,
    )
    assert legacy_cfg.validation_window_days == 14

    with pytest.raises(SystemExit) as invalid_exc:
        parser.parse_args(["--validation-window-weeks", "3"])
    assert invalid_exc.value.code == 2

    with pytest.raises(SystemExit) as conflict_exc:
        parser.parse_args(["--validation-window-weeks", "2", "--validation-window-days", "14"])
    assert conflict_exc.value.code == 2


@pytest.mark.parametrize("weeks", [1, 2, 4])
@pytest.mark.parametrize("delay_hours", [0, 24, 72])
def test_train_py_trainer_n_weeks_and_delay_no_future_leakage(weeks: int, delay_hours: int):
    captured: dict = {}

    def fake_train_model(dataset, train_config):  # noqa: ANN001
        captured["config"] = train_config
        train_df, val_df = split_training_data(
            dataset,
            validation_start=train_config["validation_start"],
            validation_end=train_config["validation_end"],
            training_window_days=train_config["training_window_days"],
            min_train_samples=train_config["min_train_samples"],
        )
        captured["train_df"] = train_df
        captured["val_df"] = val_df
        return {"run_id": "run-n-weeks", "model_uri": "models:/m-1", "metrics": {}, "params": {}}

    # Use a non-hourly, non-UTC requested_at to verify floor + UTC normalization
    tz_plus_7 = timezone(timedelta(hours=7))
    requested_at = datetime(2016, 6, 1, 19, 45, 30, tzinfo=tz_plus_7)  # 12:45:30 UTC
    requested_at_utc = requested_at.astimezone(UTC)

    start = datetime(2016, 4, 1, 0, 0, tzinfo=UTC)
    frame = _make_feature_frame(start=start, hours=70 * 24)

    trainer = TrainPyTrainer(tracking_uri="http://localhost:5000", train_fn=fake_train_model)
    cfg = RetrainingConfig(
        training_window_days=14,
        validation_window_weeks=weeks,
        label_delay_hours=delay_hours,
        minimum_training_samples=24,
    )
    req = RetrainingRequest(trigger_type=TriggerType.SCHEDULED, requested_at=requested_at)

    artifact = trainer.train(frame, config=cfg, request=req)
    assert artifact.run_id == "run-n-weeks"

    val_start = datetime.fromisoformat(captured["config"]["validation_start"])
    val_end = datetime.fromisoformat(captured["config"]["validation_end"])
    assert val_end - val_start == timedelta(days=weeks * 7)
    assert val_end <= requested_at_utc - timedelta(hours=delay_hours)

    val_df = captured["val_df"]
    train_df = captured["train_df"]
    assert len(val_df) == weeks * 7 * 24
    # Every selected validation label must be available strictly before requested_at_utc
    latest_label_available = val_df["target_time"].max() + pd.Timedelta(hours=delay_hours)
    assert latest_label_available <= pd.Timestamp(requested_at_utc)
    assert train_df["target_time"].max() < val_df["target_time"].min()


@pytest.mark.parametrize("weeks", [1, 2, 4])
def test_verify_champion_evaluator_forwards_expected_validation_days(weeks: int):
    commands: list[list[str]] = []

    def fake_runner(cmd, **kwargs):  # noqa: ANN001, ANN003
        commands.append(list(cmd))
        return subprocess.CompletedProcess(args=cmd, returncode=0, stdout="PASS", stderr="")

    evaluator = VerifyChampionEvaluator(runner=fake_runner)
    cfg = RetrainingConfig(validation_window_weeks=weeks)
    result = evaluator.evaluate(
        RegisteredCandidate(version="5", run_id="run-5"),
        champion_version="1",
        config=cfg,
    )

    assert result.accepted is True
    assert "--expected-validation-days" in commands[0]
    idx = commands[0].index("--expected-validation-days")
    assert commands[0][idx + 1] == str(weeks * 7)


# ---------------------------------------------------------------------------
# 4. scripts/verify_champion.py N-week window verification & overlap warning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("weeks", [1, 2, 4])
def test_verify_champion_passes_when_handoff_matches_n_weeks(tmp_path: Path, weeks: int):
    handoff_dir = _make_handoff_dir(
        tmp_path,
        start=datetime(2016, 5, 1, 0, 0, tzinfo=UTC),
        days=weeks * 7,
    )
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_mock_model_version("1", "run_champ")
    client.get_model_version.return_value = _make_mock_model_version("2", "run_cand")
    client.list_artifacts.return_value = [
        SimpleNamespace(path=f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_INPUTS_FILE}"),
        SimpleNamespace(path=f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_PREDICTIONS_FILE}"),
    ]
    client.download_artifacts.return_value = str(handoff_dir)
    client.get_run.side_effect = lambda run_id: (
        _make_mock_run(
            {"mae": 2.0, "rmse": 2.0, "persistence_mae": 10.0, "persistence_rmse": 10.0},
            params={"validation_start": "2016-05-01T00:00:00+00:00"},
        )
        if run_id == "run_champ"
        else _make_mock_run(
            {"mae": 1.0, "rmse": 1.0, "persistence_mae": 10.0, "persistence_rmse": 10.0}
        )
    )

    fake_champion_model = MagicMock()
    fake_champion_model.predict.side_effect = lambda df: [52.0] * len(df)

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        expected_validation_weeks=weeks,
        model_loader=lambda _uri: fake_champion_model,
    )

    assert result.passed is True
    assert result.details["expected_validation_days"] == weeks * 7
    assert result.details["champion_validation_span_hours"] == pytest.approx(weeks * 7 * 24)
    assert result.details["champion_train_overlap_detected"] is False


def test_verify_champion_rejects_mismatched_handoff_window(tmp_path: Path):
    # Handoff only has 1 week (7 days), but gate expects 4 weeks (28 days)
    handoff_dir = _make_handoff_dir(
        tmp_path,
        start=datetime(2016, 5, 1, 0, 0, tzinfo=UTC),
        days=7,
    )
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_mock_model_version("1", "run_champ")
    client.get_model_version.return_value = _make_mock_model_version("2", "run_cand")
    client.list_artifacts.return_value = [
        SimpleNamespace(path=f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_INPUTS_FILE}"),
        SimpleNamespace(path=f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_PREDICTIONS_FILE}"),
    ]
    client.download_artifacts.return_value = str(handoff_dir)
    client.get_run.return_value = _make_mock_run(
        {"mae": 1.0, "rmse": 1.0, "persistence_mae": 10.0, "persistence_rmse": 10.0}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        expected_validation_weeks=4,
        model_loader=lambda _uri: MagicMock(),
    )

    assert result.passed is False
    assert result.gate_failed == "validation_window_mismatch"


def test_verify_champion_flags_champion_train_overlap_on_4_week_window(tmp_path: Path):
    # Candidate validation starts 2016-05-01 (4 weeks), but Champion trained up to 2016-05-22
    handoff_dir = _make_handoff_dir(
        tmp_path,
        start=datetime(2016, 5, 1, 0, 0, tzinfo=UTC),
        days=28,
    )
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_mock_model_version("1", "run_champ")
    client.get_model_version.return_value = _make_mock_model_version("2", "run_cand")
    client.list_artifacts.return_value = [
        SimpleNamespace(path=f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_INPUTS_FILE}"),
        SimpleNamespace(path=f"{HANDOFF_ARTIFACT_DIR}/{HANDOFF_PREDICTIONS_FILE}"),
    ]
    client.download_artifacts.return_value = str(handoff_dir)
    client.get_run.side_effect = lambda run_id: (
        _make_mock_run(
            {"mae": 2.0, "rmse": 2.0, "persistence_mae": 10.0, "persistence_rmse": 10.0},
            params={"validation_start": "2016-05-22T00:00:00+00:00"},
        )
        if run_id == "run_champ"
        else _make_mock_run(
            {"mae": 1.0, "rmse": 1.0, "persistence_mae": 10.0, "persistence_rmse": 10.0}
        )
    )

    fake_champion_model = MagicMock()
    fake_champion_model.predict.side_effect = lambda df: [52.0] * len(df)

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        expected_validation_weeks=4,
        model_loader=lambda _uri: fake_champion_model,
    )

    assert result.passed is True
    assert result.details["champion_train_overlap_detected"] is True


def test_verify_champion_cli_and_input_validation_and_mlflow_not_found_compat():
    parser = build_verify_parser()
    args = parser.parse_args(["--candidate-version", "2", "--expected-validation-weeks", "4"])
    assert args.expected_validation_weeks == 4
    assert args.expected_validation_days is None

    with pytest.raises(SystemExit) as bad_exc:
        parser.parse_args(["--candidate-version", "2", "--expected-validation-weeks", "3"])
    assert bad_exc.value.code == 2

    client = MagicMock()
    bad_res = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        expected_validation_weeks=2,
        expected_validation_days=7,
    )
    assert bad_res.passed is False
    assert bad_res.gate_failed == "input_error"

    # Compatibility with PR #91: MLflow not-found bootstraps cleanly even with expected_validation_weeks
    client.get_model_version_by_alias.side_effect = MlflowException(
        "Registered model alias champion not found.",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    client.get_model_version.return_value = _make_mock_model_version("1", "run_1")
    client.get_run.return_value = _make_mock_run(
        {"mae": 8.0, "rmse": 15.0, "persistence_mae": 10.0, "persistence_rmse": 18.0}
    )
    bootstrap_res = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="1",
        expected_validation_weeks=2,
    )
    assert bootstrap_res.passed is True


# ---------------------------------------------------------------------------
# 4. Fixed 1-week initial champion split across 1w / 2w / 4w validation gates
# ---------------------------------------------------------------------------


def test_replay_config_initial_validation_window_days_defaults_and_validation():
    assert ReplayConfig().initial_validation_window_days == 7
    assert ReplayConfig(validation_window_days=1).initial_validation_window_days == 1

    for weeks in (1, 2, 4):
        cfg = ReplayConfig(validation_window_weeks=weeks)
        assert cfg.validation_window_days == weeks * 7
        assert cfg.initial_validation_window_days == 7

    custom = ReplayConfig(validation_window_weeks=4, initial_validation_window_days=14)
    assert custom.initial_validation_window_days == 14

    for bad_initial in (0, -7, True, 7.0):
        with pytest.raises(ValueError, match="positive"):
            ReplayConfig(validation_window_weeks=2, initial_validation_window_days=bad_initial)


def test_run_replay_keeps_identical_initial_champion_across_n_week_gates():
    """Sweeping validation_window_weeks in (1, 2, 4) must start from the exact same v1."""
    start = datetime(2016, 1, 1, 0, 0, tzinfo=UTC)
    delay_hours = 24
    # 30 days initial history + 3 days stream
    all_samples = _make_beijing_samples(
        start=start,
        hours=33 * 24,
        label_delay_hours=delay_hours,
    )
    first_time = start + timedelta(days=30)
    initial_history = tuple(
        s for s in all_samples if s.forecast_at < first_time and s.label_available_at <= first_time
    )
    pending_history = tuple(
        s for s in all_samples if s.forecast_at < first_time < s.label_available_at
    )
    stream = tuple(s for s in all_samples if s.forecast_at >= first_time)

    results = {}
    for weeks in (1, 2, 4):
        cfg = ReplayConfig(
            training_window_days=14,
            validation_window_weeks=weeks,
            min_training_samples=24,
            min_validation_samples=24,
            beijing_label_delay_hours=delay_hours,
        )
        results[weeks] = run_replay(
            BeijingTrainer(),
            NoUpdatePolicy(),
            initial_history,
            stream,
            cfg,
            pending_history=pending_history,
        )

    assert results[1].initial_fingerprint == results[2].initial_fingerprint
    assert results[1].initial_fingerprint == results[4].initial_fingerprint
    assert results[1].metrics["mae"] == results[2].metrics["mae"] == results[4].metrics["mae"]
    assert [p.prediction for p in results[1].predictions] == [
        p.prediction for p in results[2].predictions
    ]
    assert [p.prediction for p in results[1].predictions] == [
        p.prediction for p in results[4].predictions
    ]
