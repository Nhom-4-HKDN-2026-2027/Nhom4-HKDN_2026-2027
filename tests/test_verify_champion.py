import json
import urllib.error
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, call, patch

import pytest

from scripts.verify_champion import (
    EVENT_MODEL_PROMOTION,
    EVENT_PROMOTION_COMPENSATION,
    TAG_PROMOTED_AT,
    TAG_PROMOTED_FROM,
    TAG_ROLLBACK_REJECTED,
    TAG_VERIFICATION_STATUS,
    build_parser,
    check_promotion_circuit_breaker,
    evaluate_gates,
    extract_metrics,
    main,
    trigger_serving_reload,
    verify_and_promote,
    verify_serving_health,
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
    client.get_model_version_by_alias.side_effect = Exception("No champion yet")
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
    client.get_model_version_by_alias.side_effect = Exception("No champion")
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
    client.get_model_version_by_alias.side_effect = Exception("No champion")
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
    client.get_model_version_by_alias.side_effect = Exception("No champion")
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
    mock_client.get_model_version_by_alias.side_effect = Exception("No champion")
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
    client.get_model_version_by_alias.side_effect = Exception("No champion yet")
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
    client.get_model_version_by_alias.side_effect = Exception("No champion yet")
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
    client.get_model_version_by_alias.side_effect = Exception("No champion")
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
# 7. Kiểm chứng Promotion Compensation (§6.3.1), Circuit Breaker & Serving HTTP
# ---------------------------------------------------------------------------


class _InMemoryRegistry:
    """Fake MLflow Registry trong bộ nhớ để kiểm thử promote & compensation."""

    def __init__(self):
        self.versions: dict[str, SimpleNamespace] = {}
        self.runs: dict[str, SimpleNamespace] = {}
        self.aliases: dict[str, str] = {}

    def register(
        self, version: str, run_id: str, metrics: dict[str, float], status: str = "READY"
    ) -> None:
        self.versions[version] = SimpleNamespace(
            version=version,
            run_id=run_id,
            status=status,
            tags={},
            creation_timestamp=1764374400000,
        )
        self.runs[run_id] = _make_run(metrics)

    def get_model_version(self, name: str, version: str):
        return self.versions[str(version)]

    def get_model_version_by_alias(self, name: str, alias: str):
        return self.versions[self.aliases[alias]]

    def get_run(self, run_id: str):
        return self.runs[run_id]

    def set_registered_model_alias(self, name: str, alias: str, version: str):
        self.aliases[alias] = str(version)

    def delete_registered_model_alias(self, name: str, alias: str):
        self.aliases.pop(alias, None)

    def set_model_version_tag(self, name: str, version: str, key: str, value: str):
        self.versions[str(version)].tags[key] = value


def _seed_registry(
    champion: str | None = "1",
    previous: str | None = None,
    v1_status: str = "READY",
) -> _InMemoryRegistry:
    """Tạo sẵn Registry có 3 phiên bản tốt dần (v1 < v2 < v3 đều thắng Persistence)."""
    reg = _InMemoryRegistry()
    base = {"persistence_mae": 10.5, "persistence_rmse": 19.5}
    reg.register("1", "run_v1", {"mae": 9.80, "rmse": 18.50, **base}, status=v1_status)
    reg.register("2", "run_v2", {"mae": 9.20, "rmse": 18.00, **base})
    reg.register("3", "run_v3", {"mae": 8.50, "rmse": 17.40, **base})
    if champion:
        reg.aliases["champion"] = champion
    if previous:
        reg.aliases["previous_champion"] = previous
    return reg


def _make_http_resp(status: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.read.return_value = json.dumps(payload or {}).encode("utf-8")
    resp.__enter__.return_value = resp
    resp.__exit__.return_value = False
    return resp


def test_promote_with_trigger_reload_succeeds_and_verifies_health(tmp_path):
    reg = _seed_registry(champion="1")
    audit_file = tmp_path / "promotion_audit.jsonl"

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        serving_url="http://api:8000",
        audit_file=audit_file,
        reload_fn=lambda u, t, to: (True, "2", "SUCCESS"),
        health_fn=lambda u, exp, to: (True, "2", "VERIFIED"),
    )

    assert (result.passed, result.promoted, result.compensated) == (True, True, False)
    assert (result.reload_status, result.serving_active_version) == ("SUCCESS", "2")
    assert reg.aliases == {"champion": "2", "previous_champion": "1"}
    v2_tags = reg.versions["2"].tags
    assert TAG_PROMOTED_AT in v2_tags and v2_tags[TAG_PROMOTED_FROM] == "1"
    assert v2_tags[TAG_VERIFICATION_STATUS] == "passed" and TAG_ROLLBACK_REJECTED not in v2_tags

    records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1 and records[0]["event"] == EVENT_MODEL_PROMOTION
    assert records[0]["reload_triggered"] is True and records[0]["reload_status"] == "SUCCESS"


def test_compensation_restores_champion_and_prior_previous_on_reload_failure(tmp_path):
    """§6.3.1 + Bẫy A/B: v3 fail reload -> trả @champion=v2 VÀ @previous_champion=v1."""
    reg = _seed_registry(champion="2", previous="1")
    audit_file = tmp_path / "promotion_audit.jsonl"
    reloads = iter([(False, None, "HTTP_500"), (True, "2", "SUCCESS")])
    health_calls: list[str] = []

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="3",
        promote=True,
        trigger_reload=True,
        audit_file=audit_file,
        reload_fn=lambda u, t, to: next(reloads),
        health_fn=lambda u, exp, to: (health_calls.append(exp) or True, exp, "VERIFIED"),
    )

    assert (result.passed, result.promoted, result.gate_failed) == (
        False,
        False,
        "promotion_compensation",
    )
    assert (result.compensated, result.compensation_verified) == (True, True)
    assert reg.aliases == {"champion": "2", "previous_champion": "1"}
    assert health_calls == ["2"]
    assert TAG_ROLLBACK_REJECTED not in reg.versions["3"].tags
    assert TAG_PROMOTED_AT not in reg.versions["3"].tags

    rec = json.loads(audit_file.read_text(encoding="utf-8").splitlines()[0])
    assert rec["event"] == EVENT_PROMOTION_COMPENSATION and rec["rejected_tagged"] is False
    assert (rec["restored_champion_version"], rec["restored_previous_alias_version"]) == ("2", "1")


def test_compensation_deletes_previous_alias_when_none_existed_before_promote(tmp_path):
    """Trước promote chỉ có @champion=1; v2 fail -> trả @champion=1 và gỡ @previous_champion."""
    reg = _seed_registry(champion="1", previous=None)
    reloads = iter([(False, None, "FAILED:timeout"), (True, "1", "SUCCESS")])

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
        reload_fn=lambda u, t, to: next(reloads),
        health_fn=lambda u, exp, to: (True, exp, "VERIFIED"),
    )

    assert result.passed is False and result.compensated and result.compensation_verified
    assert reg.aliases == {"champion": "1"}
    assert TAG_ROLLBACK_REJECTED not in reg.versions["2"].tags


def test_compensation_triggers_when_serving_loads_unexpected_version(tmp_path):
    """§6.3.1: POST /reload trả HTTP 200 nhưng active model_version lệch (vd ghim MODEL_URI)."""
    reg = _seed_registry(champion="1")
    reloads = iter([(True, "1", "SUCCESS"), (True, "1", "SUCCESS")])

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
        reload_fn=lambda u, t, to: next(reloads),
        health_fn=lambda u, exp, to: (True, "1", "VERIFIED"),
    )

    assert (result.passed, result.gate_failed, result.reload_status) == (
        False,
        "promotion_compensation",
        "VERSION_MISMATCH",
    )
    assert result.compensated and result.compensation_verified
    assert reg.aliases["champion"] == "1" and TAG_ROLLBACK_REJECTED not in reg.versions["2"].tags


def test_compensation_triggers_when_health_check_fails_after_reload(tmp_path):
    """POST /reload báo v2 nhưng GET /health không khớp -> chạy Compensation."""
    reg = _seed_registry(champion="1")
    reloads = iter([(True, "2", "SUCCESS"), (True, "1", "SUCCESS")])
    healths = iter([(False, "1", "HEALTH_VERSION_MISMATCH"), (True, "1", "VERIFIED")])

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
        reload_fn=lambda u, t, to: next(reloads),
        health_fn=lambda u, exp, to: next(healths),
    )

    assert (result.passed, result.gate_failed, result.reload_status) == (
        False,
        "promotion_compensation",
        "HEALTH_MISMATCH",
    )
    assert result.compensated and result.compensation_verified
    assert reg.aliases["champion"] == "1" and TAG_ROLLBACK_REJECTED not in reg.versions["2"].tags


def test_compensation_deletes_champion_alias_on_initial_deployment_failure(tmp_path):
    """§6.3.1: Lần deploy đầu tiên (chưa có @champion cũ) fail reload -> xóa alias @champion."""
    reg = _seed_registry(champion=None)
    calls = {"reload": 0, "health": 0}

    def fake_reload(u, t, to):
        calls["reload"] += 1
        return False, None, "FAILED:connection_refused"

    def fake_health(u, exp, to):
        calls["health"] += 1
        return False, None, "HEALTH_FAILED"

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="1",
        promote=True,
        trigger_reload=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
        reload_fn=fake_reload,
        health_fn=fake_health,
    )

    assert (result.passed, result.compensated, result.compensation_verified) == (False, True, True)
    assert result.details["compensation"]["alias_deleted"] is True
    assert "champion" not in reg.aliases and calls == {"reload": 1, "health": 0}
    assert TAG_ROLLBACK_REJECTED not in reg.versions["1"].tags


def test_compensation_alerts_and_marks_unverified_when_restore_reload_also_fails(tmp_path, capsys):
    """Serving sập hẳn -> MLflow vẫn về bản cũ nhưng compensation_verified=False và in P1 ALERT."""
    reg = _seed_registry(champion="1")

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
        reload_fn=lambda u, t, to: (False, None, "FAILED:down"),
        health_fn=lambda u, exp, to: (False, None, "HEALTH_FAILED:down"),
    )

    assert (result.passed, result.compensated, result.compensation_verified) == (False, True, False)
    assert reg.aliases["champion"] == "1" and "P1 ALERT" in capsys.readouterr().out
    assert TAG_ROLLBACK_REJECTED not in reg.versions["2"].tags


def test_circuit_breaker_blocks_after_two_compensations_and_resets_after_force_success(tmp_path):
    """§6.3.1: Miễn cooldown 30 phút nhưng Circuit Breaker chặn sau 2 lần lỗi liên tiếp."""
    reg = _seed_registry(champion="1")
    audit_file = tmp_path / "promotion_audit.jsonl"

    for _ in range(2):
        resps = iter([(False, None, "HTTP_500"), (True, "1", "SUCCESS")])
        res = verify_and_promote(
            client=reg,
            model_name="pm25_forecasting",
            candidate_version="2",
            promote=True,
            trigger_reload=True,
            audit_file=audit_file,
            max_consecutive_compensations=2,
            reload_fn=lambda u, t, to, it=resps: next(it),
            health_fn=lambda u, exp, to: (True, exp, "VERIFIED"),
        )
        assert res.gate_failed == "promotion_compensation" and res.compensated

    assert check_promotion_circuit_breaker("pm25_forecasting", 2, audit_file)[:2] == (False, 2)

    # Lần 3: Circuit Breaker chặn trước khi gọi Serving hay sửa MLflow
    r3_calls: list[int] = []
    r3 = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        audit_file=audit_file,
        max_consecutive_compensations=2,
        reload_fn=lambda u, t, to: (r3_calls.append(1) or True, "2", "SUCCESS"),
        health_fn=lambda u, exp, to: (True, exp, "VERIFIED"),
    )
    assert (r3.passed, r3.gate_failed, r3_calls) == (False, "circuit_breaker_open", [])

    # Lần 4 (--force thành công) -> reset streak -> Lần 5 chạy bình thường không cần --force
    r4 = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        force=True,
        audit_file=audit_file,
        max_consecutive_compensations=2,
        reload_fn=lambda u, t, to: (True, "2", "SUCCESS"),
        health_fn=lambda u, exp, to: (True, "2", "VERIFIED"),
    )
    r5 = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="3",
        promote=True,
        trigger_reload=True,
        audit_file=audit_file,
        max_consecutive_compensations=2,
        reload_fn=lambda u, t, to: (True, "3", "SUCCESS"),
        health_fn=lambda u, exp, to: (True, "3", "VERIFIED"),
    )
    assert r4.passed and r4.promoted and r5.passed and r5.promoted
    assert reg.aliases["champion"] == "3"


def test_compensation_is_exempt_from_30min_rollback_cooldown(tmp_path):
    """§6.3.1: Vừa có auto-rollback trong 30 phút -> Promotion Compensation vẫn chạy ngay."""
    from scripts.rollback_champion import execute_rollback

    reg = _seed_registry(champion="2", previous="1")
    rb = execute_rollback(
        client=reg,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        cooldown_minutes=30,
        audit_file=tmp_path / "rollback_audit.jsonl",
        now=datetime(2026, 12, 2, 10, 0, tzinfo=timezone.utc),
    )
    assert rb.success and reg.aliases["champion"] == "1"

    resps = iter([(False, None, "HTTP_503"), (True, "1", "SUCCESS")])
    res = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="3",
        promote=True,
        trigger_reload=True,
        audit_file=tmp_path / "promotion_audit.jsonl",
        reload_fn=lambda u, t, to: next(resps),
        health_fn=lambda u, exp, to: (True, "1", "VERIFIED"),
    )
    assert res.gate_failed == "promotion_compensation" and res.compensated
    assert reg.aliases["champion"] == "1" and TAG_ROLLBACK_REJECTED not in reg.versions["3"].tags


def test_promote_with_trigger_reload_dry_run_does_not_call_serving_or_mutate_mlflow(tmp_path):
    reg = _seed_registry(champion="1")
    audit_file = tmp_path / "promotion_audit.jsonl"
    called = False

    def fail_if_called(*args, **kwargs):
        nonlocal called
        called = True
        return True, "2", "SUCCESS"

    result = verify_and_promote(
        client=reg,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        trigger_reload=True,
        dry_run=True,
        audit_file=audit_file,
        reload_fn=fail_if_called,
        health_fn=fail_if_called,
    )

    assert (result.passed, result.dry_run, result.promoted, result.reload_status) == (
        True,
        True,
        False,
        "DRY_RUN",
    )
    assert called is False and reg.aliases["champion"] == "1" and not audit_file.exists()


def test_candidate_not_ready_is_blocked_before_promotion():
    reg = _seed_registry(champion=None, v1_status="PENDING_REGISTRATION")
    result = verify_and_promote(
        client=reg, model_name="pm25_forecasting", candidate_version="1", promote=True
    )
    assert (result.passed, result.promoted, result.gate_failed) == (
        False,
        False,
        "candidate_not_ready",
    )
    assert "champion" not in reg.aliases


def test_http_helpers_reload_health_and_cli_flags():
    with patch(
        "scripts.verify_champion.urllib.request.urlopen",
        return_value=_make_http_resp(200, {"status": "reloaded", "model_version": "3"}),
    ) as mock_open:
        assert trigger_serving_reload("http://api:8000/", admin_token="tok", timeout=5) == (
            True,
            "3",
            "SUCCESS",
        )
        req_arg = mock_open.call_args.args[0]
        assert req_arg.full_url == "http://api:8000/reload"
        assert req_arg.get_header("X-admin-token") == "tok"

    with patch(
        "scripts.verify_champion.urllib.request.urlopen",
        side_effect=urllib.error.HTTPError("http://api:8000/reload", 500, "Err", {}, None),
    ):
        assert trigger_serving_reload("http://api:8000") == (False, None, "HTTP_500")

    with patch(
        "scripts.verify_champion.urllib.request.urlopen",
        return_value=_make_http_resp(
            200, {"status": "healthy", "model_loaded": True, "model_version": "3"}
        ),
    ):
        assert verify_serving_health("http://api:8000", "3") == (True, "3", "VERIFIED")

    with patch(
        "scripts.verify_champion.urllib.request.urlopen",
        return_value=_make_http_resp(
            200, {"status": "healthy", "model_loaded": False, "model_version": "3"}
        ),
    ):
        ok, _, status = verify_serving_health("http://api:8000", "3")
        assert (ok, status) == (False, "MODEL_NOT_LOADED")

    args = build_parser().parse_args(
        [
            "--candidate-version",
            "2",
            "--promote",
            "--trigger-reload",
            "--serving-url",
            "http://api:8000",
            "--serving-timeout",
            "15",
            "--max-consecutive-compensations",
            "3",
            "--force",
        ]
    )
    assert (args.trigger_reload, args.serving_url, args.serving_timeout) == (
        True,
        "http://api:8000",
        15,
    )
    assert (args.max_consecutive_compensations, args.force) == (3, True)
