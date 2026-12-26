import json
import urllib.error
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from scripts.rollback_champion import (
    TAG_ROLLBACK_AT,
    TAG_ROLLBACK_REASON,
    TAG_ROLLBACK_REJECTED,
    build_parser,
    execute_rollback,
    main,
    trigger_serving_reload,
)


def _make_model_version(
    version: str,
    run_id: str | None = "run_default",
    status: str = "READY",
    tags: dict[str, str] | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        version=version,
        run_id=run_id,
        status=status,
        tags=tags or {},
    )


def _make_run(mae: float, rmse: float) -> SimpleNamespace:
    return SimpleNamespace(data=SimpleNamespace(metrics={"mae": mae, "rmse": rmse}))


def _make_mock_http_response(status: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.read.return_value = json.dumps(payload or {"model_version": "1"}).encode("utf-8")
    cm = MagicMock()
    cm.__enter__.return_value = resp
    cm.__exit__.return_value = False
    return cm


def _build_standard_client(
    champion_ver: str = "3",
    previous_ver: str | None = "1",
    target_status: str = "READY",
    target_tags: dict[str, str] | None = None,
) -> MagicMock:
    client = MagicMock()
    champ_obj = _make_model_version(champion_ver, f"run_v{champion_ver}")
    prev_obj = (
        _make_model_version(
            previous_ver,
            f"run_v{previous_ver}",
            status=target_status,
            tags=target_tags,
        )
        if previous_ver is not None
        else None
    )

    def _get_by_alias(name: str, alias: str):
        if alias == "champion":
            return champ_obj
        if alias == "previous_champion" and prev_obj is not None:
            return prev_obj
        raise Exception(f"Alias @{alias} not found")

    client.get_model_version_by_alias.side_effect = _get_by_alias
    client.get_model_version.side_effect = lambda name, version: _make_model_version(
        version=version,
        run_id=f"run_v{version}",
        status=target_status,
        tags=target_tags,
    )
    client.get_run.side_effect = lambda run_id: (
        _make_run(9.02, 17.39) if run_id == "run_v1" else _make_run(14.50, 25.10)
    )
    return client


# ---------------------------------------------------------------------------
# 1. Minh chứng chế độ --auto: không hỏi (y/N), tra @previous_champion (bỏ qua v2 bị reject)
# ---------------------------------------------------------------------------


def test_auto_rollback_resolves_previous_champion_skips_prompt_and_reloads(tmp_path):
    """Minh chứng: v3 lỗi -> rollback về @previous_champion (v1), bỏ qua v2 & không input()."""
    client = _build_standard_client(champion_ver="3", previous_ver="1")
    audit_file = tmp_path / "rollback_audit.jsonl"
    fixed_now = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)

    def _forbid_prompt(_prompt: str) -> str:
        raise AssertionError("Không được gọi input(y/N) ở chế độ --auto!")

    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_mock_http_response(200, {"model_version": "1"}),
    ) as mock_urlopen:
        result = execute_rollback(
            client=client,
            model_name="pm25_forecasting",
            auto=True,
            trigger_reload=True,
            reason="P95 latency > 500ms for 3 checks",
            audit_file=audit_file,
            confirm_fn=_forbid_prompt,
            now=fixed_now,
        )

    assert result.success is True
    assert result.skipped is False
    assert result.mode == "auto"
    assert result.from_version == "3"
    assert result.to_version == "1"
    assert result.reload_status == "SUCCESS"
    assert result.rejected_tagged is True

    # Chuyển @champion sang v1
    client.set_registered_model_alias.assert_called_once_with(
        name="pm25_forecasting", alias="champion", version="1"
    )
    # Đánh dấu bản lỗi v3 bằng tag rollback_rejected=true
    tag_calls = {c.kwargs["key"]: c.kwargs for c in client.set_model_version_tag.call_args_list}
    assert tag_calls[TAG_ROLLBACK_REJECTED]["version"] == "3"
    assert tag_calls[TAG_ROLLBACK_REJECTED]["value"] == "true"
    assert TAG_ROLLBACK_REASON in tag_calls
    assert TAG_ROLLBACK_AT in tag_calls

    # Đã gửi POST /reload
    mock_urlopen.assert_called_once()

    # Kiểm tra Audit Log JSONL
    assert audit_file.exists()
    records = [json.loads(line) for line in audit_file.read_text(encoding="utf-8").splitlines()]
    assert len(records) == 1
    assert records[0]["event"] == "MODEL_ROLLBACK"
    assert records[0]["mode"] == "auto"
    assert records[0]["from_version"] == "3"
    assert records[0]["to_version"] == "1"
    assert records[0]["reload_status"] == "SUCCESS"
    assert records[0]["rejected_tagged"] is True


def test_auto_rollback_fails_safely_when_previous_champion_missing(tmp_path):
    """Minh chứng: thiếu @previous_champion -> fail-fast an toàn, KHÔNG trừ lùi version - 1."""
    client = _build_standard_client(champion_ver="3", previous_ver=None)

    result = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        audit_file=tmp_path / "rollback_audit.jsonl",
    )

    assert result.success is False
    assert "previous_champion" in result.message
    client.set_registered_model_alias.assert_not_called()


# ---------------------------------------------------------------------------
# 2. Minh chứng Anti-Flapping Cooldown (30 phút) & Van xả cho Replay (--cooldown-minutes 0)
# ---------------------------------------------------------------------------


def test_auto_rollback_blocked_during_cooldown_and_allowed_after_expiry(tmp_path):
    client = _build_standard_client(champion_ver="3", previous_ver="1")
    audit_file = tmp_path / "rollback_audit.jsonl"
    t0 = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)

    # Lần 1 tại t0: thành công và ghi audit log
    first = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        cooldown_minutes=30,
        audit_file=audit_file,
        now=t0,
    )
    assert first.success is True

    # Lần 2 tại t0 + 10 phút: BỊ CHẶN bởi cooldown 30 phút
    client.reset_mock()
    client = _build_standard_client(champion_ver="4", previous_ver="1")
    blocked = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        cooldown_minutes=30,
        audit_file=audit_file,
        now=t0 + timedelta(minutes=10),
    )
    assert blocked.success is False
    assert "cooldown" in blocked.message.lower()
    client.set_registered_model_alias.assert_not_called()

    # Lần 3 tại t0 + 31 phút: HẾT cooldown -> được phép rollback
    allowed = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        cooldown_minutes=30,
        audit_file=audit_file,
        now=t0 + timedelta(minutes=31),
    )
    assert allowed.success is True
    client.set_registered_model_alias.assert_called_once()


def test_auto_rollback_escape_hatches_for_replay_and_emergency(tmp_path):
    """Minh chứng van xả: cooldown_minutes=0 (Replay của Nhi) và force=True (khẩn cấp)."""
    audit_file = tmp_path / "rollback_audit.jsonl"
    t0 = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)

    # Ghi nhận 1 lần rollback vừa xảy ra cách đây 2 phút
    execute_rollback(
        client=_build_standard_client(champion_ver="2", previous_ver="1"),
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        audit_file=audit_file,
        now=t0,
    )

    # Van xả 1: cooldown_minutes=0 cho bài Replay tua nhanh
    res_replay = execute_rollback(
        client=_build_standard_client(champion_ver="3", previous_ver="1"),
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        cooldown_minutes=0,
        audit_file=audit_file,
        now=t0 + timedelta(minutes=2),
    )
    assert res_replay.success is True

    # Van xả 2: force=True cho operator xử lý khẩn cấp
    res_force = execute_rollback(
        client=_build_standard_client(champion_ver="4", previous_ver="1"),
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        cooldown_minutes=30,
        force=True,
        audit_file=audit_file,
        now=t0 + timedelta(minutes=3),
    )
    assert res_force.success is True


# ---------------------------------------------------------------------------
# 3. Minh chứng Circuit Breaker & Guardrails cơ bản
# ---------------------------------------------------------------------------


def test_auto_rollback_circuit_breaker_blocks_rejected_target(tmp_path):
    """Minh chứng: @previous_champion cũng bị tag rollback_rejected -> dừng chống ping-pong."""
    client = _build_standard_client(
        champion_ver="3",
        previous_ver="1",
        target_tags={TAG_ROLLBACK_REJECTED: "true"},
    )

    blocked = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        audit_file=tmp_path / "rollback_audit.jsonl",
    )
    assert blocked.success is False
    assert "circuit breaker" in blocked.message.lower()
    client.set_registered_model_alias.assert_not_called()

    # Operator dùng --force có thể ghi đè khi cần
    forced = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=False,
        force=True,
        audit_file=tmp_path / "rollback_audit.jsonl",
    )
    assert forced.success is True


def test_rollback_skips_when_target_already_champion(tmp_path):
    client = _build_standard_client(champion_ver="1", previous_ver="1")

    result = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        to_version="1",
        skip_confirm=True,
        audit_file=tmp_path / "rollback_audit.jsonl",
    )

    assert result.success is True
    assert result.skipped is True
    client.set_registered_model_alias.assert_not_called()


def test_rollback_fails_when_target_status_not_ready(tmp_path):
    client = _build_standard_client(
        champion_ver="2", previous_ver="1", target_status="FAILED_REGISTRATION"
    )

    result = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        audit_file=tmp_path / "rollback_audit.jsonl",
    )

    assert result.success is False
    assert "READY" in result.message
    client.set_registered_model_alias.assert_not_called()


# ---------------------------------------------------------------------------
# 4. Minh chứng --dry-run, Manual Mode (y/N) và Eventual Consistency (/reload lỗi)
# ---------------------------------------------------------------------------


def test_dry_run_validates_without_mutating_mlflow_reload_or_audit(tmp_path):
    client = _build_standard_client(champion_ver="3", previous_ver="1")
    audit_file = tmp_path / "rollback_audit.jsonl"

    result = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        auto=True,
        trigger_reload=True,
        dry_run=True,
        audit_file=audit_file,
    )

    assert result.success is True
    assert result.dry_run is True
    assert result.reload_status == "DRY_RUN"
    client.set_registered_model_alias.assert_not_called()
    assert not audit_file.exists()


def test_manual_rollback_respects_user_confirmation_prompt(tmp_path):
    client = _build_standard_client(champion_ver="2", previous_ver="1")
    audit_file = tmp_path / "rollback_audit.jsonl"

    cancelled = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        to_version="1",
        auto=False,
        skip_confirm=False,
        confirm_fn=lambda _: "n",
        audit_file=audit_file,
    )
    assert cancelled.success is True
    assert cancelled.skipped is True
    client.set_registered_model_alias.assert_not_called()

    confirmed = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        to_version="1",
        auto=False,
        skip_confirm=False,
        confirm_fn=lambda _: "y",
        audit_file=audit_file,
    )
    assert confirmed.success is True
    assert confirmed.skipped is False
    assert confirmed.rejected_tagged is False  # Chế độ thủ công mặc định không gắn blacklist oan
    client.set_registered_model_alias.assert_called_once()
    client.set_model_version_tag.assert_not_called()


def test_manual_rollback_marks_rejected_only_when_explicitly_requested(tmp_path):
    client = _build_standard_client(champion_ver="2", previous_ver="1")
    result = execute_rollback(
        client=client,
        model_name="pm25_forecasting",
        to_version="1",
        auto=False,
        skip_confirm=True,
        mark_rejected=True,
        audit_file=tmp_path / "rollback_audit.jsonl",
    )

    assert result.success is True
    assert result.rejected_tagged is True
    tag_keys = {c.kwargs["key"] for c in client.set_model_version_tag.call_args_list}
    assert TAG_ROLLBACK_REJECTED in tag_keys


def test_eventual_consistency_when_serving_reload_unreachable(tmp_path):
    """Minh chứng Trade-off 5: Serving /reload lỗi -> MLflow vẫn giữ alias an toàn & ghi FAILED."""
    client = _build_standard_client(champion_ver="3", previous_ver="1")
    audit_file = tmp_path / "rollback_audit.jsonl"

    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        side_effect=urllib.error.URLError("Connection refused"),
    ):
        result = execute_rollback(
            client=client,
            model_name="pm25_forecasting",
            auto=True,
            trigger_reload=True,
            audit_file=audit_file,
        )

    assert result.success is True
    assert result.reload_status == "FAILED"
    client.set_registered_model_alias.assert_called_once_with(
        name="pm25_forecasting", alias="champion", version="1"
    )
    record = json.loads(audit_file.read_text(encoding="utf-8").splitlines()[0])
    assert record["reload_status"] == "FAILED"


def test_trigger_serving_reload_attaches_admin_token_header():
    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_mock_http_response(200, {"model_version": "1"}),
    ) as mock_urlopen:
        status = trigger_serving_reload("http://localhost:8000", admin_token="secret-token")

    assert status == "SUCCESS"
    sent_req = mock_urlopen.call_args.args[0]
    assert sent_req.get_header("X-admin-token") == "secret-token"


# ---------------------------------------------------------------------------
# 5. Kiểm chứng CLI Parser (--to-version vs --auto, --no-reload)
# ---------------------------------------------------------------------------


def test_cli_parser_enforces_mutually_exclusive_target_or_auto():
    parser = build_parser()
    with pytest.raises(SystemExit):
        parser.parse_args([])  # thiếu cả --to-version và --auto
    with pytest.raises(SystemExit):
        parser.parse_args(["--to-version", "1", "--auto"])  # truyền cả 2 cùng lúc


def test_cli_main_auto_enables_reload_by_default_and_respects_no_reload():
    with (
        patch("scripts.rollback_champion.mlflow.set_tracking_uri"),
        patch("scripts.rollback_champion.MlflowClient"),
        patch("scripts.rollback_champion.execute_rollback") as mock_exec,
    ):
        mock_exec.return_value = SimpleNamespace(success=True)

        assert main(["--auto", "--dry-run"]) == 0
        assert mock_exec.call_args.kwargs["trigger_reload"] is True

        assert main(["--auto", "--no-reload", "--dry-run"]) == 0
        assert mock_exec.call_args.kwargs["trigger_reload"] is False


# ---------------------------------------------------------------------------
# 6. Kiểm chứng vòng đời khép kín E2E (verify_champion <-> rollback_champion)
# ---------------------------------------------------------------------------


class _InMemoryMlflowRegistry:
    """Giả lập trạng thái MLflow Model Registry để test nối tiếp 2 script."""

    def __init__(self):
        self.versions: dict[str, SimpleNamespace] = {}
        self.runs: dict[str, SimpleNamespace] = {}
        self.aliases: dict[str, str] = {}

    def register(self, version: str, run_id: str, metrics: dict[str, float]) -> None:
        self.versions[version] = SimpleNamespace(
            version=version,
            run_id=run_id,
            status="READY",
            tags={},
            creation_timestamp=1764374400000,
        )
        self.runs[run_id] = SimpleNamespace(
            data=SimpleNamespace(metrics=metrics),
            info=SimpleNamespace(start_time=1764374400000),
        )

    def get_model_version_by_alias(self, name: str, alias: str):
        if alias not in self.aliases:
            from mlflow.exceptions import MlflowException
            from mlflow.protos.databricks_pb2 import INVALID_PARAMETER_VALUE

            raise MlflowException(
                f"Registered model alias {alias} not found.",
                error_code=INVALID_PARAMETER_VALUE,
            )
        return self.versions[self.aliases[alias]]

    def get_model_version(self, name: str, version: str):
        if version not in self.versions:
            raise Exception(f"Version {version} not found")
        return self.versions[version]

    def search_model_versions(self, _filter: str):
        return list(self.versions.values())

    def get_run(self, run_id: str):
        return self.runs[run_id]

    def set_registered_model_alias(self, name: str, alias: str, version: str):
        self.aliases[alias] = str(version)

    def set_model_version_tag(self, name: str, version: str, key: str, value: str):
        self.versions[str(version)].tags[key] = value


def test_end_to_end_lifecycle_promote_reject_auto_rollback_and_block_repromotion(tmp_path):
    """Test nối tiếp 2 script: v1 promote -> v2 reject -> v3 promote -> v3 lỗi auto-rollback v1."""
    from scripts.verify_champion import verify_and_promote

    registry = _InMemoryMlflowRegistry()
    registry.register(
        "1",
        "run_v1",
        {"mae": 9.02, "rmse": 17.39, "persistence_mae": 9.66, "persistence_rmse": 18.62},
    )
    registry.register(
        "2",
        "run_v2_bad",
        {"mae": 9.00, "rmse": 17.35, "persistence_mae": 9.66, "persistence_rmse": 18.62},
    )
    registry.register(
        "3",
        "run_v3_faulty_sla",
        {"mae": 8.40, "rmse": 17.10, "persistence_mae": 9.66, "persistence_rmse": 18.62},
    )

    promo_audit = tmp_path / "promotion_audit.jsonl"
    rb_audit = tmp_path / "rollback_audit.jsonl"

    # Bước 1: v1 lên @champion đầu tiên
    r1 = verify_and_promote(
        registry, "pm25_forecasting", candidate_version="1", promote=True, audit_file=promo_audit
    )
    assert r1.passed and r1.promoted
    assert registry.aliases["champion"] == "1"

    # Bước 2: v2 chỉ giảm 0.22% MAE -> bị từ chối ở Lớp 2, @champion vẫn là v1
    r2 = verify_and_promote(
        registry,
        "pm25_forecasting",
        candidate_version="2",
        promote=True,
        audit_file=promo_audit,
        require_same_week=False,
    )
    assert not r2.passed and r2.gate_failed == "gate2_champion"
    assert registry.aliases["champion"] == "1"

    # Bước 3: v3 đạt chuẩn -> tự lưu @previous_champion=1 rồi thăng hạng @champion=3
    r3 = verify_and_promote(
        registry,
        "pm25_forecasting",
        candidate_version="3",
        promote=True,
        audit_file=promo_audit,
        require_same_week=False,
    )
    assert r3.passed and r3.promoted
    assert registry.aliases["previous_champion"] == "1"
    assert registry.aliases["champion"] == "3"

    # Bước 4: v3 gặp lỗi SLA trên production -> auto-rollback bỏ qua v2, quay thẳng về v1
    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_mock_http_response(200, {"model_version": "1"}),
    ):
        rb = execute_rollback(
            registry,
            "pm25_forecasting",
            auto=True,
            trigger_reload=True,
            reason="Serving P95 latency > 500ms",
            audit_file=rb_audit,
        )
    assert rb.success and rb.to_version == "1"
    assert registry.aliases["champion"] == "1"
    assert registry.versions["3"].tags[TAG_ROLLBACK_REJECTED] == "true"

    # Bước 5: Pipeline retraining thử promote lại v3 -> bị chặn ngay bởi blacklist tag
    r3_retry = verify_and_promote(
        registry, "pm25_forecasting", candidate_version="3", promote=True, audit_file=promo_audit
    )
    assert not r3_retry.passed
    assert r3_retry.gate_failed == "blacklisted_version"
    assert registry.aliases["champion"] == "1"
