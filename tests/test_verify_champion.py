import json
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest
from mlflow.exceptions import MlflowException
from mlflow.protos.databricks_pb2 import (
    INTERNAL_ERROR,
    INVALID_PARAMETER_VALUE,
    RESOURCE_DOES_NOT_EXIST,
)

from scripts.verify_champion import (
    TAG_PROMOTED_AT,
    TAG_PROMOTED_FROM,
    TAG_ROLLBACK_REJECTED,
    TAG_VERIFICATION_STATUS,
    evaluate_gates,
    extract_metrics,
    main,
    verify_and_promote,
)


def _no_champion_error() -> MlflowException:
    return MlflowException(
        "Registered model alias champion not found.",
        error_code=INVALID_PARAMETER_VALUE,
    )


def _make_run(metrics: dict[str, float], start_time_ms: int = 1764374400000) -> SimpleNamespace:
    return SimpleNamespace(
        data=SimpleNamespace(metrics=metrics),
        info=SimpleNamespace(start_time=start_time_ms),
    )


def _make_model_version(
    version: str,
    run_id: str | None,
    tags: dict[str, str] | None = None,
    creation_timestamp: int = 1764374400000,
) -> SimpleNamespace:
    return SimpleNamespace(
        version=version,
        run_id=run_id,
        tags=tags or {},
        creation_timestamp=creation_timestamp,
    )


# ---------------------------------------------------------------------------
# 1. Kiểm chứng Contract 4 metrics bắt buộc (không fallback hardcode)
# ---------------------------------------------------------------------------


def test_extract_metrics_raises_when_required_metric_missing():
    client = MagicMock()
    client.get_run.return_value = _make_run(
        {"mae": 9.0, "rmse": 17.0, "persistence_mae": 9.6}  # thiếu persistence_rmse
    )

    with pytest.raises(ValueError, match="persistence_rmse"):
        extract_metrics(client, "run_missing_metric", "Candidate")


def test_verify_fails_when_candidate_missing_required_metrics():
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.get_model_version.return_value = _make_model_version("1", "run_incomplete")
    client.get_run.return_value = _make_run({"mae": 9.0, "rmse": 17.0})

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="1",
        promote=True,
    )

    assert result.passed is False
    assert result.promoted is False
    assert result.gate_failed == "candidate_metrics_missing"
    client.set_registered_model_alias.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Kiểm chứng logic 2 lớp tuần tự (Baseline Gate Short-Circuit & Champion Gate)
# ---------------------------------------------------------------------------


def test_gate1_baseline_failure_short_circuits_gate2():
    cand = {
        "mae": 10.5,  # tệ hơn persistence_mae (9.66)
        "rmse": 17.0,
        "persistence_mae": 9.66,
        "persistence_rmse": 18.62,
    }
    champ = {
        "mae": 12.0,  # giả sử champion còn tệ hơn, vẫn PHẢI dừng ở Lớp 1
        "rmse": 20.0,
        "persistence_mae": 9.66,
        "persistence_rmse": 18.62,
    }

    res = evaluate_gates(cand, champ)

    assert res["g1_pass"] is False
    assert res["g2_evaluated"] is False
    assert res["all_pass"] is False
    assert res["gate_failed"] == "gate1_baseline"


def test_initial_bootstrap_passes_gate1_without_existing_champion():
    cand = {
        "mae": 9.02,
        "rmse": 17.39,
        "persistence_mae": 9.66,
        "persistence_rmse": 18.62,
    }

    res = evaluate_gates(cand, champion_metrics=None)

    assert res["g1_pass"] is True
    assert res["g2_evaluated"] is False
    assert res["all_pass"] is True
    assert res["gate_failed"] is None


def test_gate2_rejects_insufficient_mae_improvement():
    champ = {"mae": 10.0, "rmse": 18.0, "persistence_mae": 12.0, "persistence_rmse": 20.0}
    cand = {
        "mae": 9.85,  # chỉ giảm 1.5% < 2.0%
        "rmse": 17.5,
        "persistence_mae": 12.0,
        "persistence_rmse": 20.0,
    }

    res = evaluate_gates(cand, champ)

    assert res["g1_pass"] is True
    assert res["g2_evaluated"] is True
    assert res["g2_mae_pass"] is False
    assert res["all_pass"] is False
    assert res["gate_failed"] == "gate2_champion"


def test_gate2_rejects_excessive_rmse_regression():
    champ = {"mae": 10.0, "rmse": 18.0, "persistence_mae": 12.0, "persistence_rmse": 20.0}
    cand = {
        "mae": 9.5,  # giảm 5.0% >= 2.0%
        "rmse": 18.3,  # tăng +1.67% > +1.0%
        "persistence_mae": 12.0,
        "persistence_rmse": 20.0,
    }

    res = evaluate_gates(cand, champ)

    assert res["g2_mae_pass"] is True
    assert res["g2_rmse_pass"] is False
    assert res["all_pass"] is False
    assert res["gate_failed"] == "gate2_champion"


def test_gate2_boundary_exact_thresholds_pass():
    champ = {"mae": 10.0, "rmse": 20.0, "persistence_mae": 15.0, "persistence_rmse": 25.0}
    cand = {
        "mae": 9.8,  # giảm đúng 2.0%
        "rmse": 20.2,  # tăng đúng +1.0%
        "persistence_mae": 15.0,
        "persistence_rmse": 25.0,
    }

    res = evaluate_gates(cand, champ)

    assert res["g2_mae_pass"] is True
    assert res["g2_rmse_pass"] is True
    assert res["all_pass"] is True


def test_gate2_zero_champion_metric_does_not_raise_zero_division():
    champ = {"mae": 0.0, "rmse": 0.0, "persistence_mae": 1.0, "persistence_rmse": 1.0}
    cand = {"mae": 0.5, "rmse": 0.5, "persistence_mae": 1.0, "persistence_rmse": 1.0}

    res = evaluate_gates(cand, champ)

    assert res["delta_mae_pct"] == 0.0
    assert res["all_pass"] is False


# ---------------------------------------------------------------------------
# 3. Minh chứng cơ chế lưu @previous_champion (khắc phục bẫy version - 1)
# ---------------------------------------------------------------------------


def test_promote_saves_previous_champion_before_switching_champion(tmp_path):
    """Minh chứng: v1=@champion, v2 bị reject, v3 đạt -> lưu @previous_champion=v1 trước."""
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_model_version("1", "run_v1")
    client.get_model_version.return_value = _make_model_version("3", "run_v3")
    client.get_run.side_effect = lambda run_id: (
        _make_run({"mae": 9.02, "rmse": 17.39, "persistence_mae": 9.66, "persistence_rmse": 18.62})
        if run_id == "run_v1"
        else _make_run(
            {"mae": 8.50, "rmse": 17.20, "persistence_mae": 9.66, "persistence_rmse": 18.62}
        )
    )
    audit_file = tmp_path / "promotion_audit.jsonl"

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="3",
        promote=True,
        audit_file=audit_file,
        require_same_week=False,
    )

    assert result.passed is True
    assert result.promoted is True
    assert result.previous_champion_saved == "1"

    # Phải gọi đúng thứ tự: lưu @previous_champion (v1) TRƯỚC rồi mới gán @champion (v3)
    assert client.set_registered_model_alias.call_args_list == [
        call(name="pm25_forecasting", alias="previous_champion", version="1"),
        call(name="pm25_forecasting", alias="champion", version="3"),
    ]

    # Kiểm tra metadata tags gắn trên phiên bản mới
    tag_keys = {c.kwargs["key"] for c in client.set_model_version_tag.call_args_list}
    assert {TAG_PROMOTED_AT, TAG_PROMOTED_FROM, TAG_VERIFICATION_STATUS}.issubset(tag_keys)

    # Kiểm tra Audit Log JSONL
    assert audit_file.exists()
    records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["event"] == "MODEL_PROMOTION"
    assert records[0]["promoted_version"] == "3"
    assert records[0]["previous_champion_version"] == "1"


def test_promote_does_not_overwrite_previous_champion_with_same_version(tmp_path):
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.get_model_version.return_value = _make_model_version("1", "run_v1")
    client.get_run.return_value = _make_run(
        {"mae": 9.02, "rmse": 17.39, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="1",
        promote=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
    )

    assert result.passed is True
    assert result.promoted is True
    assert result.previous_champion_saved is None
    assert client.set_registered_model_alias.call_args_list == [
        call(name="pm25_forecasting", alias="champion", version="1")
    ]


# ---------------------------------------------------------------------------
# 4. Minh chứng Blacklist Guardrail (rollback_rejected=true) & Escape Hatch
# ---------------------------------------------------------------------------


def test_blacklisted_candidate_is_blocked_by_default():
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.get_model_version.return_value = _make_model_version(
        "4", "run_v4", tags={TAG_ROLLBACK_REJECTED: "true"}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="4",
        promote=True,
        allow_rejected=False,
    )

    assert result.passed is False
    assert result.promoted is False
    assert result.gate_failed == "blacklisted_version"
    client.set_registered_model_alias.assert_not_called()


def test_blacklisted_candidate_can_be_overridden_with_allow_rejected(tmp_path):
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.get_model_version.return_value = _make_model_version(
        "4", "run_v4", tags={TAG_ROLLBACK_REJECTED: "true"}
    )
    client.get_run.return_value = _make_run(
        {"mae": 8.5, "rmse": 17.0, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="4",
        promote=True,
        allow_rejected=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
    )

    assert result.passed is True
    assert result.promoted is True


# ---------------------------------------------------------------------------
# 5. Minh chứng chế độ --dry-run & CLI entrypoint không cần MLflow thật
# ---------------------------------------------------------------------------


def test_promote_dry_run_does_not_mutate_mlflow_or_write_audit(tmp_path):
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_model_version("1", "run_v1")
    client.get_model_version.return_value = _make_model_version("2", "run_v2")
    client.get_run.side_effect = lambda run_id: (
        _make_run({"mae": 9.50, "rmse": 18.00, "persistence_mae": 10.0, "persistence_rmse": 19.0})
        if run_id == "run_v1"
        else _make_run(
            {"mae": 8.90, "rmse": 17.50, "persistence_mae": 10.0, "persistence_rmse": 19.0}
        )
    )
    audit_file = tmp_path / "promotion_audit.jsonl"

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        dry_run=True,
        audit_file=audit_file,
        require_same_week=False,
    )

    assert result.passed is True
    assert result.dry_run is True
    assert result.promoted is False
    assert result.previous_champion_saved == "1"
    client.set_registered_model_alias.assert_not_called()
    assert not audit_file.exists()


def test_verify_requires_candidate_version_or_run_id():
    client = MagicMock()
    result = verify_and_promote(client=client, model_name="pm25_forecasting")

    assert result.passed is False
    assert result.gate_failed == "input_error"


def test_cli_main_returns_zero_on_pass_and_one_on_fail():
    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.side_effect = _no_champion_error()
    mock_client.get_model_version.return_value = _make_model_version("1", "run_v1")
    mock_client.get_run.return_value = _make_run(
        {"mae": 9.0, "rmse": 17.0, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    with (
        patch("scripts.verify_champion.mlflow.set_tracking_uri"),
        patch("scripts.verify_champion.MlflowClient", return_value=mock_client),
    ):
        assert main(["--candidate-version", "1", "--dry-run"]) == 0

    mock_client.get_run.return_value = _make_run(
        {"mae": 11.0, "rmse": 20.0, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )
    with (
        patch("scripts.verify_champion.mlflow.set_tracking_uri"),
        patch("scripts.verify_champion.MlflowClient", return_value=mock_client),
    ):
        assert main(["--candidate-version", "1", "--dry-run"]) == 1


# ---------------------------------------------------------------------------
# 6. Kiểm chứng nhánh --candidate-run-id & hiển thị toán tử >= khi trượt Lớp 1
# ---------------------------------------------------------------------------


def test_verify_by_candidate_run_id_resolves_registered_and_unregistered_runs(tmp_path):
    """Kiểm chứng nhánh truyền --candidate-run-id (như run 0a7f3e49 của Thiện)."""
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.search_model_versions.return_value = [
        _make_model_version("2", "0a7f3e49309b4f7590e01a5e61939b9c")
    ]
    client.get_run.return_value = _make_run(
        {"mae": 9.02, "rmse": 17.39, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    # Trường hợp 1: Run ID đã được đăng ký thành Version 2 -> promote thành công
    res_registered = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_run_id="0a7f3e49309b4f7590e01a5e61939b9c",
        promote=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
    )
    assert res_registered.passed is True
    assert res_registered.promoted is True
    assert res_registered.candidate_version == "2"

    # Trường hợp 2: Run ID chưa đăng ký version nào -> kiểm chứng vẫn PASS nhưng chưa gán alias
    client.reset_mock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.search_model_versions.return_value = []
    client.get_run.return_value = _make_run(
        {"mae": 9.02, "rmse": 17.39, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    res_unregistered = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_run_id="unregistered_run_123",
        promote=True,
    )
    assert res_unregistered.passed is True
    assert res_unregistered.promoted is False
    assert res_unregistered.candidate_version == "Candidate"
    client.set_registered_model_alias.assert_not_called()


def test_gate1_failure_display_prints_ge_operator(capsys):
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = _no_champion_error()
    client.get_model_version.return_value = _make_model_version("1", "run_bad")
    client.get_run.return_value = _make_run(
        {"mae": 11.0, "rmse": 20.0, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="1",
    )
    captured = capsys.readouterr().out

    assert result.passed is False
    assert "11.00 >= 9.66" in captured
    assert "20.00 >= 18.62" in captured
    assert "11.00 < 9.66" not in captured


# ---------------------------------------------------------------------------
# 7. Kiểm chứng chấm lại @champion trên cùng tuần validation của Candidate
# ---------------------------------------------------------------------------


def _write_handoff_dir(
    root_dir,
    targets: list[float],
    pm25_values: list[float],
    target_times: list[str] | None = None,
):
    import pandas as pd

    handoff_dir = root_dir / "handoff"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    n = len(targets)
    inputs_df = pd.DataFrame(
        {
            "station_id": ["beijing_Aotizhongxin"] * n,
            "pm25_ug_m3": pm25_values,
            "pm25_lag_1h": pm25_values,
            "pm25_lag_3h": pm25_values,
            "pm25_lag_24h": pm25_values,
            "hour": [0] * n,
            "weekday": [0] * n,
            "month": [4] * n,
            "temperature_c": [15.0] * n,
            "relative_humidity_pct": [50.0] * n,
            "wind_speed_m_s": [2.0] * n,
            "wind_direction_deg": [90.0] * n,
            "precipitation_mm": [0.0] * n,
        }
    )
    inputs_df.to_parquet(handoff_dir / "validation_inputs.parquet", index=False)

    eval_df = pd.DataFrame(
        {
            "station_id": ["beijing_Aotizhongxin"] * n,
            "target_time": target_times or [f"2016-04-01T0{i}:00:00+00:00" for i in range(n)],
            "target": targets,
            "prediction": targets,
            "persistence_prediction": pm25_values,
        }
    )
    eval_df.to_csv(handoff_dir / "validation_predictions.csv", index=False)
    return str(handoff_dir)


def test_same_week_handoff_rescores_champion_instead_of_using_stale_run_mae(tmp_path):
    """Champion có MAE cũ=4.0 trên tuần khác, nhưng khi chấm lại trên tuần Candidate MAE=10.0."""
    import numpy as np

    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_model_version("7", "run_champ_old")
    client.get_model_version.return_value = _make_model_version("53", "run_cand_apr")
    client.get_run.side_effect = lambda run_id: (
        _make_run({"mae": 4.0, "rmse": 5.0, "persistence_mae": 4.5, "persistence_rmse": 5.5})
        if run_id == "run_champ_old"
        else _make_run({"mae": 7.9, "rmse": 9.5, "persistence_mae": 8.2, "persistence_rmse": 10.0})
    )
    client.list_artifacts.return_value = [
        SimpleNamespace(path="handoff/validation_inputs.parquet"),
        SimpleNamespace(path="handoff/validation_predictions.csv"),
    ]
    client.download_artifacts.side_effect = lambda run_id, path, dst_path: _write_handoff_dir(
        tmp_path / "dl",
        targets=[20.0, 20.0, 20.0],
        pm25_values=[12.0, 12.0, 12.0],
    )

    loaded_uris: list[str] = []

    class _FakeChampionModel:
        def predict(self, inputs):
            # Champion sai số 10.0 trên tuần Candidate (dự đoán 10.0 khi target=20.0)
            return np.full(len(inputs), 10.0)

    def fake_loader(uri: str):
        loaded_uris.append(uri)
        return _FakeChampionModel()

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="53",
        promote=True,
        audit_file=tmp_path / "audit.jsonl",
        model_loader=fake_loader,
    )

    assert loaded_uris == ["models:/pm25_forecasting/7"]
    assert result.passed is True
    assert result.promoted is True
    assert result.details["champion_evaluation_mode"] == "same_week_handoff"
    assert result.details["champion_mae"] == pytest.approx(10.0)
    assert result.details["champion_rmse"] == pytest.approx(10.0)


def test_same_week_handoff_rejects_when_champion_performs_better_on_candidate_week(tmp_path):
    """Champion có MAE cũ=12.0, nhưng chấm lại trên tuần Candidate MAE=5.0 -> từ chối Candidate."""
    import numpy as np

    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_model_version("7", "run_champ")
    client.get_model_version.return_value = _make_model_version("54", "run_cand")
    client.get_run.side_effect = lambda run_id: (
        _make_run({"mae": 12.0, "rmse": 15.0, "persistence_mae": 14.0, "persistence_rmse": 17.0})
        if run_id == "run_champ"
        else _make_run({"mae": 7.3, "rmse": 9.0, "persistence_mae": 7.5, "persistence_rmse": 9.5})
    )
    client.list_artifacts.return_value = [
        SimpleNamespace(path="handoff/validation_inputs.parquet"),
        SimpleNamespace(path="handoff/validation_predictions.csv"),
    ]
    client.download_artifacts.side_effect = lambda run_id, path, dst_path: _write_handoff_dir(
        tmp_path / "dl",
        targets=[20.0, 20.0],
        pm25_values=[12.0, 12.0],
    )

    class _StrongChampionModel:
        def predict(self, inputs):
            return np.full(len(inputs), 15.0)  # MAE = 5.0 < Candidate MAE 7.3

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="54",
        promote=True,
        audit_file=tmp_path / "audit.jsonl",
        model_loader=lambda _uri: _StrongChampionModel(),
    )

    assert result.passed is False
    assert result.promoted is False
    assert result.gate_failed == "gate2_champion"
    assert result.details["champion_evaluation_mode"] == "same_week_handoff"
    assert result.details["champion_mae"] == pytest.approx(5.0)
    client.set_registered_model_alias.assert_not_called()


def test_missing_handoff_artifacts_rejected_by_default():
    """Mặc định require_same_week=True: thiếu handoff artifacts -> từ chối Candidate ngay."""
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_model_version("1", "run_v1")
    client.get_model_version.return_value = _make_model_version("2", "run_v2")
    client.get_run.side_effect = lambda run_id: (
        _make_run({"mae": 10.0, "rmse": 12.0, "persistence_mae": 11.0, "persistence_rmse": 13.0})
        if run_id == "run_v1"
        else _make_run(
            {"mae": 8.0, "rmse": 10.0, "persistence_mae": 11.0, "persistence_rmse": 13.0}
        )
    )
    client.list_artifacts.return_value = []

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
    )

    assert result.passed is False
    assert result.promoted is False
    assert result.gate_failed == "candidate_handoff_missing"
    client.set_registered_model_alias.assert_not_called()


def test_cli_manual_no_require_same_week_flag_allows_stored_fallback():
    """Chạy tay với --no-require-same-week được tắt ràng buộc; mặc định vẫn từ chối."""
    mock_client = MagicMock()
    mock_client.get_model_version_by_alias.return_value = _make_model_version("1", "run_v1")
    mock_client.get_model_version.return_value = _make_model_version("2", "run_v2")
    mock_client.get_run.side_effect = lambda run_id: (
        _make_run({"mae": 10.0, "rmse": 12.0, "persistence_mae": 11.0, "persistence_rmse": 13.0})
        if run_id == "run_v1"
        else _make_run(
            {"mae": 8.0, "rmse": 10.0, "persistence_mae": 11.0, "persistence_rmse": 13.0}
        )
    )
    mock_client.list_artifacts.return_value = []

    with (
        patch("scripts.verify_champion.mlflow.set_tracking_uri"),
        patch("scripts.verify_champion.MlflowClient", return_value=mock_client),
    ):
        assert main(["--candidate-version", "2", "--dry-run"]) == 1
        assert main(["--candidate-version", "2", "--dry-run", "--no-require-same-week"]) == 0


def test_same_week_handoff_error_does_not_silently_fallback_to_stored_metrics(tmp_path):
    client = MagicMock()
    client.get_model_version_by_alias.return_value = _make_model_version("1", "run_v1")
    client.get_model_version.return_value = _make_model_version("2", "run_v2")
    client.get_run.return_value = _make_run(
        {"mae": 8.0, "rmse": 10.0, "persistence_mae": 9.0, "persistence_rmse": 11.0}
    )
    client.list_artifacts.return_value = [
        SimpleNamespace(path="handoff/validation_inputs.parquet"),
        SimpleNamespace(path="handoff/validation_predictions.csv"),
    ]
    client.download_artifacts.side_effect = lambda run_id, path, dst_path: _write_handoff_dir(
        tmp_path / "dl",
        targets=[20.0, 20.0],
        pm25_values=[12.0, 12.0],
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        model_loader=MagicMock(side_effect=RuntimeError("model load failed")),
    )

    assert result.passed is False
    assert result.gate_failed == "champion_eval_failed"


# ---------------------------------------------------------------------------
# 8. Kiểm chứng chỉ coi là chưa có @champion khi MLflow trả về lỗi không tìm thấy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "error",
    [
        ConnectionError("Connection refused to MLflow tracking server"),
        MlflowException("MLflow internal server error", error_code=INTERNAL_ERROR),
        MlflowException("Invalid parameter value", error_code=INVALID_PARAMETER_VALUE),
    ],
)
def test_mlflow_lookup_errors_stop_instead_of_bootstrapping(error):
    """Lỗi kết nối / lỗi nội bộ MLflow phải DỪNG, không được coi như chưa có @champion."""
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = error
    client.get_model_version.return_value = _make_model_version("2", "run_v2")
    client.get_run.return_value = _make_run(
        {"mae": 8.0, "rmse": 10.0, "persistence_mae": 11.0, "persistence_rmse": 13.0}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
    )

    assert result.passed is False
    assert result.promoted is False
    assert result.gate_failed == "champion_lookup_error"
    client.set_registered_model_alias.assert_not_called()


def test_mlflow_resource_does_not_exist_allows_initial_bootstrap(tmp_path):
    """Khi model chưa đăng ký lần nào (RESOURCE_DOES_NOT_EXIST), cho phép bootstrap qua Lớp 1."""
    client = MagicMock()
    client.get_model_version_by_alias.side_effect = MlflowException(
        "Registered Model with name=pm25_forecasting not found",
        error_code=RESOURCE_DOES_NOT_EXIST,
    )
    client.get_model_version.return_value = _make_model_version("1", "run_v1")
    client.get_run.return_value = _make_run(
        {"mae": 9.0, "rmse": 17.0, "persistence_mae": 9.66, "persistence_rmse": 18.62}
    )

    result = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="1",
        promote=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
    )

    assert result.passed is True
    assert result.promoted is True
    assert result.gate_failed is None


def test_script_runs_directly_without_pythonpath():
    """Chạy trực tiếp python scripts/verify_champion.py --help không cần PYTHONPATH=."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    script = Path(__file__).resolve().parent.parent / "scripts" / "verify_champion.py"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    completed = subprocess.run(
        [sys.executable, str(script), "--help"],
        cwd=str(Path(__file__).resolve().parent.parent / "scripts"),
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert "--require-same-week" in completed.stdout
