# Tầng điều phối Watchdog: Smoke Test, Fast Path Live và Slow Path + 72h Bake Window.

from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import pandas as pd
from mlflow.tracking import MlflowClient

from scripts.rollback_champion import execute_rollback
from watchdog.adapters import (
    append_jsonl,
    get_champion_info,
    has_incident_already_rolled_back,
    query_prometheus_fast_metrics,
    run_serving_smoke_test,
)
from watchdog.evaluators import (
    build_drift_event,
    decide_slow_path_action,
    evaluate_fast_path_snapshot,
    evaluate_slow_path_df,
    parse_utc_timestamp,
)
from watchdog.models import (
    FastPathConfig,
    FastPathMetricsSnapshot,
    SlowPathConfig,
    SmokeTestEvaluation,
    WatchdogContext,
    WatchdogDecision,
)


def _audit(ctx: WatchdogContext, ts: datetime, event: str, path: str, **extra: Any) -> None:
    record = {
        "timestamp": ts.isoformat(),
        "event": event,
        "path": path,
        "model_name": ctx.model_name,
        "dry_run": ctx.dry_run,
        **extra,
    }
    append_jsonl(record, ctx.resolved_watchdog_audit(), dry_run=ctx.dry_run)


def _trigger_rollback(
    client: MlflowClient,
    ctx: WatchdogContext,
    path: str,
    champ_ver: str | None,
    reason: str,
    ts: datetime,
    details: dict[str, Any],
) -> WatchdogDecision:
    # Kiểm tra Incident Circuit Breaker rồi gọi rollback_champion.execute_rollback(--auto).
    if not ctx.force and has_incident_already_rolled_back(
        ctx.model_name, champ_ver, ctx.resolved_watchdog_audit()
    ):
        p1_msg = (
            f"P1 ESCALATION: Model '{ctx.model_name}' Version {champ_ver} vừa là bản được "
            f"rollback về nhưng vẫn vi phạm ({reason}). Dừng auto-rollback (tối đa 1 lần/sự cố)."
        )
        print(f"[✗] {p1_msg}")
        _audit(
            ctx,
            ts,
            "WATCHDOG_P1_ESCALATION",
            path,
            champion_version=champ_ver,
            reason=p1_msg,
            details=details,
        )
        return WatchdogDecision(
            action="ESCALATE_P1",
            path=path,
            model_name=ctx.model_name,
            champion_version=champ_ver,
            reason=p1_msg,
            dry_run=ctx.dry_run,
            details=details,
        )

    rb_res = execute_rollback(
        client=client,
        model_name=ctx.model_name,
        alias=ctx.alias,
        previous_alias=ctx.previous_alias,
        auto=True,
        trigger_reload=ctx.trigger_reload,
        serving_url=ctx.serving_url,
        reason=f"[watchdog:{path}] {reason}",
        dry_run=ctx.dry_run,
        cooldown_minutes=ctx.cooldown_minutes,
        force=ctx.force,
        audit_file=ctx.rollback_audit_file,
        admin_token=ctx.admin_token,
        now=ts,
    )

    if rb_res.success:
        _audit(
            ctx,
            ts,
            "WATCHDOG_ROLLBACK",
            path,
            from_version=rb_res.from_version,
            to_version=rb_res.to_version,
            reload_status=rb_res.reload_status,
            reason=reason,
            details=details,
        )
        return WatchdogDecision(
            action="ROLLBACK",
            path=path,
            model_name=ctx.model_name,
            champion_version=champ_ver,
            reason=reason,
            dry_run=ctx.dry_run,
            rollback_result=rb_res,
            details=details,
        )

    msg_lower = rb_res.message.lower()
    if "circuit breaker" in msg_lower:
        action, ev = "ESCALATE_P1", "WATCHDOG_P1_ESCALATION"
    elif "cooldown" in msg_lower:
        action, ev = "COOLDOWN_BLOCKED", "WATCHDOG_COOLDOWN_BLOCKED"
    else:
        action, ev = "ERROR", "WATCHDOG_ROLLBACK_ERROR"

    _audit(ctx, ts, ev, path, champion_version=champ_ver, reason=rb_res.message, details=details)
    return WatchdogDecision(
        action=action,
        path=path,
        model_name=ctx.model_name,
        champion_version=champ_ver,
        reason=rb_res.message,
        dry_run=ctx.dry_run,
        rollback_result=rb_res,
        details=details,
    )


def run_smoke_check(
    client: MlflowClient,
    ctx: WatchdogContext,
    payloads: list[dict[str, Any]],
    fast_config: FastPathConfig,
    smoke_runner: Callable[
        [str, list[dict[str, Any]], FastPathConfig], SmokeTestEvaluation
    ] = run_serving_smoke_test,
    now: datetime | None = None,
) -> WatchdogDecision:
    # Chạy Post-Reload Smoke Test và rollback ngay khi vi phạm ngưỡng tuyệt đối.
    ts = parse_utc_timestamp(now) or datetime.now(timezone.utc)
    champ_ver, _, _ = get_champion_info(
        client, ctx.model_name, ctx.alias, ctx.resolved_promotion_audit()
    )
    ev = smoke_runner(ctx.serving_url, payloads, fast_config)
    details = {
        "total_requests": ev.total_requests,
        "errors_5xx": ev.errors_5xx,
        "invalid_outputs": ev.invalid_outputs,
        "p95_latency_ms": round(ev.p95_latency_ms, 2),
    }

    if not ev.breached:
        print(f"[✓] [SMOKE] PASS: {ev.total_requests} reqs, P95={ev.p95_latency_ms:.1f}ms.")
        _audit(ctx, ts, "WATCHDOG_CHECK_OK", "smoke", champion_version=champ_ver, details=details)
        return WatchdogDecision(
            action="NO_ACTION",
            path="smoke",
            model_name=ctx.model_name,
            champion_version=champ_ver,
            reason="Smoke test đạt chuẩn SLA và output sanity.",
            dry_run=ctx.dry_run,
            details=details,
        )

    reason = "; ".join(ev.reasons)
    print(f"[!] [SMOKE] VI PHẠM: {reason}")
    return _trigger_rollback(client, ctx, "smoke", champ_ver, reason, ts, details)


def run_fast_path_check(
    client: MlflowClient,
    ctx: WatchdogContext,
    fast_config: FastPathConfig,
    current_streak: int = 0,
    metrics_fetcher: Callable[
        [str, FastPathConfig], FastPathMetricsSnapshot
    ] = query_prometheus_fast_metrics,
    now: datetime | None = None,
) -> tuple[WatchdogDecision, int]:
    # Chạy 1 chu kỳ Fast Path Live polling qua Prometheus, trả về (decision, new_streak).
    ts = parse_utc_timestamp(now) or datetime.now(timezone.utc)
    champ_ver, _, _ = get_champion_info(
        client, ctx.model_name, ctx.alias, ctx.resolved_promotion_audit()
    )

    try:
        snap = metrics_fetcher(ctx.prometheus_url, fast_config)
    except Exception as ex:
        msg = f"Không thể truy vấn Prometheus tại {ctx.prometheus_url}: {ex}"
        print(f"[!] [FAST] {msg}")
        return (
            WatchdogDecision("ERROR", "fast", ctx.model_name, champ_ver, msg, ctx.dry_run),
            current_streak,
        )

    ev = evaluate_fast_path_snapshot(snap, fast_config, current_streak=current_streak)
    details = {
        "window": fast_config.window,
        "total_requests": round(snap.total_requests, 2),
        "min_requests": fast_config.min_requests,
        "p95_latency_ms": round(snap.p95_latency_ms, 2),
        "error_5xx_rate_pct": round(snap.error_5xx_rate_pct, 4),
        "invalid_output_rate_pct": round(snap.invalid_output_rate_pct, 4),
        "breach_streak": ev.breach_streak,
        "missing_metrics": snap.missing_metrics,
    }

    if ev.insufficient_traffic:
        print(f"[*] [FAST] {ev.reasons[0]}")
        return (
            WatchdogDecision(
                "INSUFFICIENT_TRAFFIC",
                "fast",
                ctx.model_name,
                champ_ver,
                ev.reasons[0],
                ctx.dry_run,
                details=details,
            ),
            0,
        )

    if not ev.breached:
        print(f"[✓] [FAST] OK: reqs={snap.total_requests:.0f}, P95={snap.p95_latency_ms:.1f}ms.")
        _audit(ctx, ts, "WATCHDOG_CHECK_OK", "fast", champion_version=champ_ver, details=details)
        return (
            WatchdogDecision(
                "NO_ACTION",
                "fast",
                ctx.model_name,
                champ_ver,
                "Fast Path trong ngưỡng.",
                ctx.dry_run,
                details=details,
            ),
            0,
        )

    reason = "; ".join(ev.reasons)
    if not ev.should_trigger:
        msg = f"Vi phạm lần {ev.breach_streak}/{fast_config.consecutive_breaches}: {reason}"
        print(f"[!] [FAST] {msg} (chờ xác nhận liên tiếp).")
        return (
            WatchdogDecision(
                "NO_ACTION", "fast", ctx.model_name, champ_ver, msg, ctx.dry_run, details=details
            ),
            ev.breach_streak,
        )

    full_reason = f"{reason} ({ev.breach_streak} lần liên tiếp)"
    print(f"[✗] [FAST] {full_reason} -> Kích hoạt auto-rollback!")
    return _trigger_rollback(client, ctx, "fast", champ_ver, full_reason, ts, details), 0


def run_slow_path_check(
    client: MlflowClient,
    ctx: WatchdogContext,
    df: pd.DataFrame,
    slow_config: SlowPathConfig,
    promoted_at_override: str | datetime | None = None,
    now: datetime | None = None,
) -> WatchdogDecision:
    # Chạy Slow Path: Rolling 24h theo trạm -> xét 72h Bake Window -> Rollback hoặc Drift Event.
    ts = parse_utc_timestamp(now) or datetime.now(timezone.utc)
    champ_ver, promoted_at, champ_metrics = get_champion_info(
        client,
        ctx.model_name,
        ctx.alias,
        ctx.resolved_promotion_audit(),
        promoted_at_override=promoted_at_override,
    )

    ev = evaluate_slow_path_df(df, slow_config, champion_metrics=champ_metrics)
    details: dict[str, Any] = {
        "thresholds": ev.thresholds_used,
        "max_rolling_mae": ev.max_rolling_mae,
        "max_rolling_rmse": ev.max_rolling_rmse,
        "max_rolling_abs_bias": ev.max_rolling_abs_bias,
        "breach_stations": ev.breach_stations,
        "breach_event_time": ev.breach_event_time.isoformat() if ev.breach_event_time else None,
        "promoted_at": promoted_at.isoformat() if promoted_at else None,
        "bake_window_hours": slow_config.bake_window_hours,
    }

    if not ev.breached:
        print(f"[✓] [SLOW] OK: max_MAE={ev.max_rolling_mae}, max_RMSE={ev.max_rolling_rmse}.")
        _audit(ctx, ts, "WATCHDOG_CHECK_OK", "slow", champion_version=champ_ver, details=details)
        return WatchdogDecision(
            "NO_ACTION",
            "slow",
            ctx.model_name,
            champ_ver,
            "Slow Path trong ngưỡng.",
            ctx.dry_run,
            details=details,
        )

    breach_ts = ev.breach_event_time or ts
    action, elapsed_hours = decide_slow_path_action(
        breach_ts, promoted_at, slow_config.bake_window_hours
    )
    details["hours_since_promotion"] = (
        round(elapsed_hours, 2) if elapsed_hours is not None else None
    )
    reason = "; ".join(ev.reasons)

    if action == "ROLLBACK":
        print(f"[✗] [SLOW] Vi phạm trong Bake Window ({elapsed_hours:.1f}h): {reason} -> Rollback!")
        return _trigger_rollback(client, ctx, "slow", champ_ver, reason, ts, details)

    drift_event = build_drift_event(
        model_name=ctx.model_name,
        model_version=champ_ver or "unknown",
        event_timestamp=breach_ts,
        sample_index=ev.breach_sample_index,
        details={
            "reason": reason,
            "breach_stations": ev.breach_stations,
            "hours_since_promotion": details["hours_since_promotion"],
            "thresholds": ev.thresholds_used,
        },
    )
    print(
        f"[!] [SLOW] Vi phạm ngoài Bake Window ({details['hours_since_promotion']}h) -> Drift Event!"
    )
    append_jsonl(drift_event, ctx.resolved_drift_events(), dry_run=ctx.dry_run)
    _audit(
        ctx,
        ts,
        "WATCHDOG_DRIFT_EVENT_EMITTED",
        "slow",
        champion_version=champ_ver,
        drift_event_id=drift_event["event_id"],
        reason=reason,
        details=details,
    )
    return WatchdogDecision(
        action="EMIT_DRIFT_EVENT",
        path="slow",
        model_name=ctx.model_name,
        champion_version=champ_ver,
        reason=reason,
        dry_run=ctx.dry_run,
        drift_event=drift_event,
        details=details,
    )
