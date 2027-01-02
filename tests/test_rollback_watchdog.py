import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

from scripts.rollback_champion import TAG_ROLLBACK_REJECTED
from scripts.rollback_watchdog import build_parser, main
from scripts.verify_champion import verify_and_promote
from watchdog import (
    EVENT_MODEL_PROMOTION,
    TAG_PROMOTED_AT,
    FastPathConfig,
    FastPathMetricsSnapshot,
    SlowPathConfig,
    WatchdogContext,
    build_drift_event,
    build_fast_path_promql,
    decide_slow_path_action,
    evaluate_fast_path_snapshot,
    evaluate_slow_path_df,
    evaluate_smoke_results,
    get_champion_info,
    has_incident_already_rolled_back,
    query_prometheus_fast_metrics,
    read_promoted_at_from_audit,
    resolve_slow_path_thresholds,
    run_fast_path_check,
    run_slow_path_check,
    run_smoke_check,
)


def _make_model_version(
    version: str,
    run_id: str | None = "run_default",
    status: str = "READY",
    tags: dict[str, str] | None = None,
    creation_timestamp: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        version=version,
        run_id=run_id,
        status=status,
        tags=dict(tags or {}),
        creation_timestamp=creation_timestamp,
    )


def _make_run(mae: float, rmse: float) -> SimpleNamespace:
    return SimpleNamespace(
        data=SimpleNamespace(
            metrics={
                "mae": mae,
                "rmse": rmse,
                "persistence_mae": mae + 2.0,
                "persistence_rmse": rmse + 2.0,
            }
        ),
        info=SimpleNamespace(start_time=1732000000000),
    )


def _make_http_resp(status: int = 200, payload: dict | None = None) -> MagicMock:
    resp = MagicMock()
    resp.status = status
    resp.read.return_value = json.dumps(payload or {"model_version": "1"}).encode("utf-8")
    cm = MagicMock()
    cm.__enter__.return_value = resp
    cm.__exit__.return_value = False
    return cm


def _build_stateful_mlflow_client(
    champion_ver: str = "3",
    previous_ver: str | None = "1",
    champion_tags: dict[str, str] | None = None,
    champion_mae: float = 9.02,
    champion_rmse: float = 17.39,
) -> MagicMock:
    versions: dict[str, SimpleNamespace] = {
        champion_ver: _make_model_version(champion_ver, f"run_v{champion_ver}", tags=champion_tags)
    }
    aliases: dict[str, str] = {"champion": champion_ver}
    runs: dict[str, SimpleNamespace] = {
        f"run_v{champion_ver}": _make_run(champion_mae, champion_rmse)
    }

    if previous_ver is not None:
        versions[previous_ver] = _make_model_version(previous_ver, f"run_v{previous_ver}")
        aliases["previous_champion"] = previous_ver
        runs[f"run_v{previous_ver}"] = _make_run(9.02, 17.39)

    client = MagicMock()
    client._aliases = aliases
    client._versions = versions

    def _get_by_alias(name: str, alias: str):
        if alias not in aliases:
            raise Exception(f"Alias @{alias} not found")
        return versions[aliases[alias]]

    client.get_model_version_by_alias.side_effect = _get_by_alias
    client.get_model_version.side_effect = lambda name, version: versions[str(version)]
    client.set_registered_model_alias.side_effect = lambda name, alias, version: (
        aliases.__setitem__(alias, str(version))
    )
    client.set_model_version_tag.side_effect = lambda name, version, key, value: versions[
        str(version)
    ].tags.__setitem__(key, value)
    client.get_run.side_effect = lambda run_id: runs[run_id]
    return client


def _build_hourly_error_df(
    hours: int = 30,
    error_val: float = 5.0,
    tail_breach_hours: int = 0,
    tail_error_val: float = 35.0,
    start_time: datetime | None = None,
    station_id: str = "beijing_Aotizhongxin",
) -> pd.DataFrame:
    t0 = start_time or datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows = []
    for idx in range(hours):
        ts = t0 + timedelta(hours=idx)
        err = (
            tail_error_val
            if (tail_breach_hours > 0 and idx >= hours - tail_breach_hours)
            else error_val
        )
        rows.append(
            {
                "station_id": station_id,
                "event_time": ts.isoformat(),
                "y_true": 50.0,
                "y_pred": 50.0 + err,
            }
        )
    return pd.DataFrame(rows)


def _ctx(tmp_path, **overrides) -> WatchdogContext:
    defaults = {
        "model_name": "pm25_forecasting",
        "rollback_audit_file": tmp_path / "rollback_audit.jsonl",
        "watchdog_audit_file": tmp_path / "watchdog_audit.jsonl",
        "promotion_audit_file": tmp_path / "promotion_audit.jsonl",
        "drift_event_file": tmp_path / "drift_events.jsonl",
    }
    defaults.update(overrides)
    return WatchdogContext(**defaults)


# ---------------------------------------------------------------------------
# 1. Fast Path: Smoke Test & PromQL cấu hình qua env (đồng bộ với Phú)
# ---------------------------------------------------------------------------
def test_smoke_evaluation_passes_healthy_batch():
    cfg = FastPathConfig(p95_latency_ms=500.0)
    responses = [{"status_code": 200, "latency_ms": 12.5, "predictions": [45.2]} for _ in range(10)]
    res = evaluate_smoke_results(responses, cfg)
    assert res.breached is False
    assert res.errors_5xx == 0
    assert res.invalid_outputs == 0


def test_smoke_evaluation_triggers_immediately_on_single_5xx_or_invalid_output():
    cfg = FastPathConfig(p95_latency_ms=500.0)
    responses_5xx = [
        {"status_code": 200, "latency_ms": 10.0, "predictions": [30.0]} for _ in range(19)
    ] + [{"status_code": 500, "latency_ms": 15.0, "predictions": []}]
    res_5xx = evaluate_smoke_results(responses_5xx, cfg)
    assert res_5xx.breached is True
    assert res_5xx.errors_5xx == 1

    responses_inv = [
        {"status_code": 200, "latency_ms": 10.0, "predictions": [float("nan")]},
        {"status_code": 200, "latency_ms": 10.0, "predictions": [1250.0]},
    ]
    res_inv = evaluate_smoke_results(responses_inv, cfg)
    assert res_inv.breached is True
    assert res_inv.invalid_outputs == 2


def test_fast_path_config_from_env_and_custom_promql(monkeypatch):
    # Tên metric PromQL và selector đọc gọn qua biến môi trường để khớp OTel của Phú.
    monkeypatch.setenv("FAST_PATH_WINDOW", "15m")
    monkeypatch.setenv("FAST_PATH_MIN_REQUESTS", "12")
    monkeypatch.setenv("PROM_METRIC_PREDICTIONS_TOTAL", "pm25_predictions_count_total")
    monkeypatch.setenv("PROM_METRIC_ERRORS_TOTAL", "pm25_http_5xx_total")
    monkeypatch.setenv("PROM_METRIC_INVALID_TOTAL", "pm25_invalid_preds_total")
    monkeypatch.setenv("PROM_METRIC_SELECTOR", 'model_name="pm25_forecasting"')

    cfg = FastPathConfig.from_env()
    assert cfg.window == "15m"
    assert cfg.min_requests == 12
    queries = build_fast_path_promql(cfg)
    assert (
        queries["total_requests"]
        == 'sum(increase(pm25_predictions_count_total{model_name="pm25_forecasting"}[15m]))'
    )
    assert "pm25_http_5xx_total" in queries["errors_5xx_count"]
    assert "pm25_invalid_preds_total" in queries["invalid_outputs_count"]


def test_query_prometheus_handles_missing_error_counters_gracefully():
    cfg = FastPathConfig()
    responses = [
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "50"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "50"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "120.5"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": []}}),
        _make_http_resp(200, {"status": "success", "data": {"result": []}}),
    ]
    with patch("watchdog.adapters.urllib.request.urlopen", side_effect=responses):
        snap = query_prometheus_fast_metrics("http://localhost:9090", cfg)

    assert snap.total_requests == 50.0
    assert snap.p95_latency_ms == 120.5
    assert cfg.errors_5xx_metric in snap.missing_metrics
    assert cfg.invalid_outputs_metric in snap.missing_metrics


def test_query_prometheus_uses_request_denominator_for_5xx_in_batch_mode():
    # Batch 12 trạm: 95 request OK (1140 predictions) + 5 request lỗi 5xx -> 5xx rate phải là 5.0%, không phải 0.44%
    cfg = FastPathConfig()
    responses = [
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "1140"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "95"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "35.0"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "5"]}]}}),
        _make_http_resp(200, {"status": "success", "data": {"result": [{"value": [0, "11.4"]}]}}),
    ]
    with patch("watchdog.adapters.urllib.request.urlopen", side_effect=responses):
        snap = query_prometheus_fast_metrics("http://localhost:9090", cfg)

    assert snap.total_requests == 100.0
    assert abs(snap.error_5xx_rate_pct - 5.0) < 1e-6
    assert abs(snap.invalid_output_rate_pct - 1.0) < 1e-6


# ---------------------------------------------------------------------------
# 2. Fast Path Live: min_requests & 3 lần vi phạm liên tiếp
# ---------------------------------------------------------------------------
def test_fast_path_respects_min_requests_threshold():
    cfg = FastPathConfig(min_requests=20, consecutive_breaches=3)
    low_traffic = FastPathMetricsSnapshot(
        total_requests=12.0,
        p95_latency_ms=900.0,
        error_5xx_rate_pct=10.0,
        invalid_output_rate_pct=0.0,
    )
    res = evaluate_fast_path_snapshot(low_traffic, cfg, current_streak=2)
    assert res.insufficient_traffic is True
    assert res.should_trigger is False
    assert res.breach_streak == 0


def test_fast_path_requires_consecutive_breaches_before_triggering(tmp_path):
    client = _build_stateful_mlflow_client(champion_ver="3", previous_ver="1")
    ctx = _ctx(tmp_path)
    cfg = FastPathConfig(min_requests=20, consecutive_breaches=3, p95_latency_ms=500.0)
    bad_snap = FastPathMetricsSnapshot(100.0, 650.0, 0.0, 0.0)

    streak = 0
    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_http_resp(200, {"model_version": "1"}),
    ):
        d1, streak = run_fast_path_check(client, ctx, cfg, streak, lambda _u, _c: bad_snap)
        assert d1.action == "NO_ACTION" and streak == 1

        d2, streak = run_fast_path_check(client, ctx, cfg, streak, lambda _u, _c: bad_snap)
        assert d2.action == "NO_ACTION" and streak == 2

        d3, streak = run_fast_path_check(client, ctx, cfg, streak, lambda _u, _c: bad_snap)
        assert d3.action == "ROLLBACK" and streak == 0
        assert client._aliases["champion"] == "1"
        assert client._versions["3"].tags[TAG_ROLLBACK_REJECTED] == "true"


# ---------------------------------------------------------------------------
# 3. Slow Path: Rolling 24h, ngưỡng động, Bake Window 72h & Drift Event UTC (Nhi)
# ---------------------------------------------------------------------------
def test_slow_path_ignores_transient_spike_and_triggers_on_3h_sustained():
    cfg = SlowPathConfig(mae_threshold=22.55, rmse_threshold=38.25, abs_bias_threshold=8.0)
    df_short = _build_hourly_error_df(
        hours=30, error_val=3.0, tail_breach_hours=2, tail_error_val=150.0
    )
    assert evaluate_slow_path_df(df_short, cfg).breached is False

    df_sustained = _build_hourly_error_df(hours=30, error_val=30.0)
    res = evaluate_slow_path_df(df_sustained, cfg)
    assert res.breached is True
    assert "beijing_Aotizhongxin" in res.breach_stations
    assert res.breach_event_time is not None and res.breach_event_time.tzinfo == timezone.utc


def test_slow_path_dynamic_thresholds_use_champion_metrics():
    cfg = SlowPathConfig(dynamic_thresholds=True, mae_multiplier=2.50, rmse_multiplier=2.20)
    thr = resolve_slow_path_thresholds(cfg, {"mae": 10.0, "rmse": 20.0})
    assert thr["mae"] == pytest.approx(25.0)
    assert thr["rmse"] == pytest.approx(44.0)


def test_slow_path_within_72h_bake_window_triggers_rollback(tmp_path):
    promoted_at = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    df = _build_hourly_error_df(hours=30, error_val=30.0, start_time=promoted_at)
    client = _build_stateful_mlflow_client(
        champion_ver="3", previous_ver="1", champion_tags={TAG_PROMOTED_AT: promoted_at.isoformat()}
    )
    ctx = _ctx(tmp_path)

    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_http_resp(200, {"model_version": "1"}),
    ):
        decision = run_slow_path_check(client, ctx, df, SlowPathConfig())

    assert decision.action == "ROLLBACK"
    assert client._aliases["champion"] == "1"
    assert not ctx.resolved_drift_events().exists()


def test_slow_path_outside_72h_emits_utc_drift_event_compatible_with_nhi(tmp_path):
    promoted_at = datetime(2026, 11, 20, 0, 0, 0, tzinfo=timezone.utc)
    df = _build_hourly_error_df(
        hours=30, error_val=30.0, start_time=datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    )
    client = _build_stateful_mlflow_client(
        champion_ver="3", previous_ver="1", champion_tags={TAG_PROMOTED_AT: promoted_at.isoformat()}
    )
    ctx = _ctx(tmp_path)

    decision = run_slow_path_check(client, ctx, df, SlowPathConfig())
    assert decision.action == "EMIT_DRIFT_EVENT"
    assert client._aliases["champion"] == "3"
    assert decision.drift_event is not None

    ev = decision.drift_event
    assert ev["model_name"] == "pm25_forecasting"
    assert ev["trigger_retraining"] is True
    assert ev["trigger_type"] == "drift"
    parsed_ts = datetime.fromisoformat(ev["timestamp"])
    parsed_req = datetime.fromisoformat(ev["requested_at"])
    assert parsed_ts.tzinfo is not None and parsed_ts.utcoffset() == timedelta(0)
    assert parsed_req.tzinfo is not None and parsed_req.utcoffset() == timedelta(0)
    assert len(ctx.resolved_drift_events().read_text(encoding="utf-8").splitlines()) == 1


def test_decide_slow_path_action_boundary_72h():
    promoted = datetime(2026, 12, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert decide_slow_path_action(promoted + timedelta(hours=72), promoted, 72.0)[0] == "ROLLBACK"
    assert (
        decide_slow_path_action(promoted + timedelta(hours=72, minutes=1), promoted, 72.0)[0]
        == "EMIT_DRIFT_EVENT"
    )


# ---------------------------------------------------------------------------
# 4. Bẫy 1 (feat/promotion-compensation): Bỏ qua PROMOTION_COMPENSATION & dry_run
# ---------------------------------------------------------------------------
def test_read_promoted_at_ignores_promotion_compensation_and_dry_run(tmp_path):
    audit_file = tmp_path / "promotion_audit.jsonl"
    records = [
        {
            "timestamp": "2026-12-01T08:00:00+00:00",
            "event": EVENT_MODEL_PROMOTION,
            "model_name": "pm25_forecasting",
            "promoted_version": "2",
            "dry_run": False,
        },
        {
            "timestamp": "2026-12-02T09:00:00+00:00",
            "event": "PROMOTION_COMPENSATION",
            "model_name": "pm25_forecasting",
            "promoted_version": "2",
            "dry_run": False,
        },
        {
            "timestamp": "2026-12-02T10:00:00+00:00",
            "event": EVENT_MODEL_PROMOTION,
            "model_name": "pm25_forecasting",
            "promoted_version": "2",
            "dry_run": True,
        },
    ]
    audit_file.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")

    expected = datetime(2026, 12, 1, 8, 0, 0, tzinfo=timezone.utc)
    assert read_promoted_at_from_audit("pm25_forecasting", "2", audit_file) == expected

    client = _build_stateful_mlflow_client(champion_ver="2", previous_ver="1", champion_tags={})
    ver, resolved_ts, _ = get_champion_info(
        client, "pm25_forecasting", promotion_audit_file=audit_file
    )
    assert ver == "2" and resolved_ts == expected


# ---------------------------------------------------------------------------
# 5. Incident Circuit Breaker (Tối đa 1 auto-rollback / sự cố -> ESCALATE_P1)
# ---------------------------------------------------------------------------
def test_incident_circuit_breaker_halts_second_rollback_and_escalates_p1(tmp_path):
    client = _build_stateful_mlflow_client(champion_ver="3", previous_ver="1")
    ctx = _ctx(tmp_path, cooldown_minutes=0)
    cfg = FastPathConfig(p95_latency_ms=500.0)
    payloads = [{"features": [{"pm25_ug_m3": 40.0}]}]

    failing = lambda _u, _p, _c: evaluate_smoke_results(  # noqa: E731
        [{"status_code": 500, "latency_ms": 20.0, "predictions": []}], cfg
    )
    healthy = lambda _u, _p, _c: evaluate_smoke_results(  # noqa: E731
        [{"status_code": 200, "latency_ms": 20.0, "predictions": [40.0]}], cfg
    )

    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_http_resp(200, {"model_version": "1"}),
    ):
        d1 = run_smoke_check(client, ctx, payloads, cfg, smoke_runner=failing)
    assert d1.action == "ROLLBACK"
    assert has_incident_already_rolled_back("pm25_forecasting", "1", ctx.resolved_watchdog_audit())

    d2 = run_smoke_check(client, ctx, payloads, cfg, smoke_runner=failing)
    assert d2.action == "ESCALATE_P1"

    d3 = run_smoke_check(client, ctx, payloads, cfg, smoke_runner=healthy)
    assert d3.action == "NO_ACTION"
    assert not has_incident_already_rolled_back(
        "pm25_forecasting", "1", ctx.resolved_watchdog_audit()
    )


# ---------------------------------------------------------------------------
# 6. E2E khép kín: verify_champion -> watchdog -> rollback_champion -> chặn tái promote
# ---------------------------------------------------------------------------
def test_e2e_promote_then_watchdog_slow_rollback_and_block_repromotion(tmp_path):
    client = _build_stateful_mlflow_client(
        champion_ver="1", previous_ver=None, champion_mae=10.0, champion_rmse=18.0
    )
    client._versions["2"] = _make_model_version("2", "run_v2")
    orig_get_run = client.get_run.side_effect
    client.get_run.side_effect = lambda run_id: (
        _make_run(9.0, 17.5) if run_id == "run_v2" else orig_get_run(run_id)
    )
    ctx = _ctx(tmp_path)

    prom_res = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        audit_file=ctx.resolved_promotion_audit(),
        require_same_week=False,
    )
    assert prom_res.passed and prom_res.promoted

    promoted_dt = datetime.fromisoformat(client._versions["2"].tags[TAG_PROMOTED_AT])
    bad_df = _build_hourly_error_df(
        hours=30, error_val=35.0, start_time=promoted_dt - timedelta(hours=20)
    )
    with patch(
        "scripts.rollback_champion.urllib.request.urlopen",
        return_value=_make_http_resp(200, {"model_version": "1"}),
    ):
        wd_res = run_slow_path_check(client, ctx, bad_df, SlowPathConfig())

    assert wd_res.action == "ROLLBACK"
    assert client._aliases["champion"] == "1"
    assert client._versions["2"].tags[TAG_ROLLBACK_REJECTED] == "true"

    reprom = verify_and_promote(
        client=client,
        model_name="pm25_forecasting",
        candidate_version="2",
        promote=True,
        audit_file=ctx.resolved_promotion_audit(),
    )
    assert reprom.passed is False and reprom.gate_failed == "blacklisted_version"


# ---------------------------------------------------------------------------
# 7. CLI Entrypoint & Dry-Run
# ---------------------------------------------------------------------------
def test_cli_parser_help_and_slow_dry_run_entrypoint(tmp_path):
    parser = build_parser()
    help_text = parser.format_help()
    assert "--mode" in help_text and "--error-5xx-pct" in help_text

    csv_path = tmp_path / "slow_eval.csv"
    _build_hourly_error_df(hours=30, error_val=30.0).to_csv(csv_path, index=False)
    mock_client = _build_stateful_mlflow_client(
        champion_ver="3",
        previous_ver="1",
        champion_tags={TAG_PROMOTED_AT: "2026-12-01T00:00:00+00:00"},
    )
    with (
        patch("scripts.rollback_watchdog.MlflowClient", return_value=mock_client),
        patch("scripts.rollback_watchdog.mlflow.set_tracking_uri"),
    ):
        code = main(
            ["--mode", "slow", "--slow-data", str(csv_path), "--dry-run", "--cooldown-minutes", "0"]
        )

    assert code == 0
    assert mock_client._aliases["champion"] == "3"


def test_build_drift_event_coerces_naive_timestamp_to_utc():
    ev = build_drift_event(
        "pm25_forecasting", "4", datetime(2026, 12, 2, 12, 30, 0), sample_index=42
    )
    assert datetime.fromisoformat(ev["timestamp"]).tzinfo == timezone.utc
    assert ev["event_id"] == "pm25_serving|mae_threshold|drift_detected|42"


# ---------------------------------------------------------------------------
# 8. Slow Path Relative Bias vs Persistence (Q4 Haze Ramp False-Rollback Fix)
# ---------------------------------------------------------------------------
def test_slow_path_relative_bias_prevents_q4_haze_false_rollback():
    # Mùa khói mù Q4: PM2.5 tăng dốc khiến cả Persistence lẫn Champion cùng trễ pha -11 µg/m³
    # (|Bias_champion| = 11.0 == |Bias_persistence| = 11.0 < 11.0 + 8.0, MAE = 11.0 < 22.55) -> không báo nhầm.
    cfg = SlowPathConfig(mae_threshold=22.55, rmse_threshold=38.25, abs_bias_threshold=8.0)
    t0 = datetime(2016, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    rows = []
    for idx in range(30):
        actual = 100.0 + 11.0 * (idx + 1)
        pers_pred = 100.0 + 11.0 * idx
        rows.append(
            {
                "station_id": "beijing_Aotizhongxin",
                "event_time": (t0 + timedelta(hours=idx)).isoformat(),
                "actual": actual,
                "prediction": pers_pred,
                "y_pred_persistence": pers_pred,
            }
        )
    res = evaluate_slow_path_df(pd.DataFrame(rows), cfg)
    assert res.breached is False
    assert res.max_rolling_abs_bias == pytest.approx(11.0)


def test_slow_path_relative_bias_still_catches_systematic_degradation():
    # Nền PM2.5 đi ngang (|Bias_persistence| = 0.0), model tệ lệch +10 µg/m³ (> 0 + 8.0 liên tiếp >= 3h) -> BREACH.
    cfg = SlowPathConfig(mae_threshold=22.55, rmse_threshold=38.25, abs_bias_threshold=8.0)
    t0 = datetime(2016, 2, 1, 0, 0, 0, tzinfo=timezone.utc)
    rows_plateau = [
        {
            "station_id": "beijing_Aotizhongxin",
            "event_time": (t0 + timedelta(hours=idx)).isoformat(),
            "actual": 50.0,
            "prediction": 60.0,
            "y_pred_persistence": 50.0,
        }
        for idx in range(30)
    ]
    res_plateau = evaluate_slow_path_df(pd.DataFrame(rows_plateau), cfg)
    assert res_plateau.breached is True
    assert any("|Bias_persistence|" in r for r in res_plateau.reasons)

    # Trong mùa khói mù (|Bias_persistence| = 11.0), model tệ lệch thêm -9.0 (|Bias_champion| = 20.0 > 11.0 + 8.0) -> BREACH.
    rows_haze_bad = []
    for idx in range(30):
        actual = 100.0 + 11.0 * (idx + 1)
        pers_pred = 100.0 + 11.0 * idx
        rows_haze_bad.append(
            {
                "station_id": "beijing_Aotizhongxin",
                "event_time": (t0 + timedelta(hours=idx)).isoformat(),
                "actual": actual,
                "prediction": pers_pred - 9.0,
                "y_pred_persistence": pers_pred,
            }
        )
    res_haze_bad = evaluate_slow_path_df(pd.DataFrame(rows_haze_bad), cfg)
    assert res_haze_bad.breached is True
    assert any("|Bias_persistence|" in r for r in res_haze_bad.reasons)


def test_slow_path_relative_rmse_prevents_q4_smog_spike_false_rollback_and_catches_worse_model():
    # Đỉnh khói mù đỏ 15/12: PM2.5 nhảy sốc khiến cả Persistence và Champion đều có RMSE = 45 > 38.25
    # (nhưng MAE < 22.55 và Champion không tệ hơn Persistence) -> không rollback nhầm.
    cfg = SlowPathConfig(mae_threshold=22.55, rmse_threshold=38.25, abs_bias_threshold=8.0)
    t0 = datetime(2016, 12, 15, 0, 0, 0, tzinfo=timezone.utc)
    rows_good = []
    for idx in range(30):
        # 2 giờ sốc +150/-150 trong cửa sổ 24h đẩy RMSE = 43.30 (> 38.25) nhưng MAE = 12.5 (< 22.55) và Bias = 0
        jump = 150.0 if idx % 24 == 5 else (-150.0 if idx % 24 == 6 else 0.0)
        pers_pred = 100.0
        actual = pers_pred + jump
        rows_good.append(
            {
                "station_id": "beijing_Aotizhongxin",
                "event_time": (t0 + timedelta(hours=idx)).isoformat(),
                "actual": actual,
                "prediction": pers_pred,
                "y_pred_persistence": pers_pred,
            }
        )
    res_good = evaluate_slow_path_df(pd.DataFrame(rows_good), cfg)
    assert res_good.max_rolling_rmse is not None and res_good.max_rolling_rmse > 38.25
    assert res_good.breached is False

    # Nếu model tệ hơn Persistence (RMSE > max(38.25, RMSE_persistence)) -> vẫn bắt và báo RMSE_persistence.
    rows_bad = []
    for r in rows_good:
        bad_r = dict(r)
        if r["actual"] != r["y_pred_persistence"]:
            bad_r["prediction"] = (
                r["y_pred_persistence"] - (r["actual"] - r["y_pred_persistence"]) * 0.25
            )
        rows_bad.append(bad_r)
    res_bad = evaluate_slow_path_df(pd.DataFrame(rows_bad), cfg)
    assert res_bad.breached is True
    assert any("RMSE_persistence" in reason for reason in res_bad.reasons)


def test_slow_path_relative_mae_prevents_extreme_smog_false_rollback_and_catches_worse_model():
    # Đỉnh khói mù đỏ 16/12: dao động lớn khiến cả Persistence và Champion đều có MAE = 30 > 22.55
    # nhưng Champion không tệ hơn Persistence -> không rollback nhầm.
    cfg = SlowPathConfig(mae_threshold=22.55, rmse_threshold=38.25, abs_bias_threshold=8.0)
    t0 = datetime(2016, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
    rows_good = [
        {
            "station_id": "beijing_Aotizhongxin",
            "event_time": (t0 + timedelta(hours=idx)).isoformat(),
            "actual": 100.0 + (30.0 if idx % 2 == 0 else -30.0),
            "prediction": 100.0,
            "y_pred_persistence": 100.0,
        }
        for idx in range(30)
    ]
    res_good = evaluate_slow_path_df(pd.DataFrame(rows_good), cfg)
    assert res_good.max_rolling_mae == pytest.approx(30.0)
    assert res_good.breached is False

    # Nhiễu nhỏ +1% trên Persistence (MAE = 30.3 <= 1.05 * 30.0 = 31.5) -> không rollback oan LightGBM thật.
    rows_tiny_excess = [
        {
            **r,
            "prediction": 100.0 + (-0.3 if i % 2 == 0 else 0.3),
        }
        for i, r in enumerate(rows_good)
    ]
    res_tiny = evaluate_slow_path_df(pd.DataFrame(rows_tiny_excess), cfg)
    assert res_tiny.max_rolling_mae == pytest.approx(30.3)
    assert res_tiny.breached is False

    # Model tệ hơn Persistence vượt biên đệm 5% (MAE = 40 > max(22.55, 1.05*30=31.5)) -> BREACH.
    rows_bad = [
        {
            **r,
            "prediction": 100.0 + (-10.0 if i % 2 == 0 else 10.0),
        }
        for i, r in enumerate(rows_good)
    ]
    res_bad = evaluate_slow_path_df(pd.DataFrame(rows_bad), cfg)
    assert res_bad.breached is True
    assert any("MAE_persistence" in reason for reason in res_bad.reasons)


def test_slow_path_ignores_pm25_lag_1h_feature_column_as_persistence():
    # Trong Feature Table (CONTRACTS.md §1.2), pm25_lag_1h là giá trị ở t-1h (trễ 2h so với target_time=t+1h).
    # Watchdog không được dùng pm25_lag_1h làm mốc Persistence kẻo bị đội trần sai số và bỏ lọt model hỏng.
    cfg = SlowPathConfig(mae_threshold=22.55, rmse_threshold=38.25, abs_bias_threshold=8.0)
    t0 = datetime(2016, 12, 16, 0, 0, 0, tzinfo=timezone.utc)
    rows = [
        {
            "station_id": "beijing_Aotizhongxin",
            "event_time": (t0 + timedelta(hours=idx)).isoformat(),
            "actual": 100.0 + (35.0 if idx % 2 == 0 else -35.0),
            "prediction": 100.0,
            "pm25_lag_1h": 100.0,
        }
        for idx in range(30)
    ]
    res = evaluate_slow_path_df(pd.DataFrame(rows), cfg)
    assert res.max_rolling_mae == pytest.approx(35.0)
    assert res.breached is True
    assert not any("MAE_persistence" in reason for reason in res.reasons)
