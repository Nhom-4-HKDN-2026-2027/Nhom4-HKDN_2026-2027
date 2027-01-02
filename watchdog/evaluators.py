# Pure domain evaluators cho Watchdog (100% không phụ thuộc mạng, đĩa hay MLflow).

import math
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from watchdog.models import (
    DEFAULT_BAKE_WINDOW_HOURS,
    FastPathConfig,
    FastPathEvaluation,
    FastPathMetricsSnapshot,
    SlowPathConfig,
    SlowPathEvaluation,
    SmokeTestEvaluation,
)


def parse_utc_timestamp(value: str | datetime | int | float | None) -> datetime | None:
    # Chuẩn hóa mọi dạng timestamp (ISO-8601, datetime, epoch ms) về UTC timezone-aware.
    if value is None:
        return None
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            return None
        dt = value.to_pydatetime()
        return dt.replace(tzinfo=timezone.utc) if dt.tzinfo is None else dt.astimezone(timezone.utc)
    if isinstance(value, datetime):
        return (
            value.replace(tzinfo=timezone.utc)
            if value.tzinfo is None
            else value.astimezone(timezone.utc)
        )
    if isinstance(value, (int, float)):
        fval = float(value)
        if not math.isfinite(fval) or fval <= 0:
            return None
        sec = fval / 1000.0 if fval > 1e11 else fval
        return datetime.fromtimestamp(sec, tz=timezone.utc)
    if isinstance(value, str) and value.strip():
        try:
            parsed = datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
            return (
                parsed.replace(tzinfo=timezone.utc)
                if parsed.tzinfo is None
                else parsed.astimezone(timezone.utc)
            )
        except ValueError:
            return None
    return None


def build_fast_path_promql(config: FastPathConfig) -> dict[str, str]:
    # Sinh câu PromQL cấu hình được tên metric, label selector và cửa sổ thời gian.
    sel = config.metric_selector.strip()
    if sel and not (sel.startswith("{") and sel.endswith("}")):
        sel = "{" + sel + "}"
    win = config.window.strip()
    return {
        "total_requests": f"sum(increase({config.requests_metric}{sel}[{win}]))",
        "http_requests_ok": f"sum(increase({config.request_count_metric}{sel}[{win}]))",
        "p95_latency_ms": (
            f"histogram_quantile(0.95, "
            f"sum by (le) (rate({config.latency_bucket_metric}{sel}[{win}]))) * 1000"
        ),
        "errors_5xx_count": f"sum(increase({config.errors_5xx_metric}{sel}[{win}]))",
        "invalid_outputs_count": f"sum(increase({config.invalid_outputs_metric}{sel}[{win}]))",
    }


def _is_prediction_invalid(val: Any, min_val: float, max_val: float) -> bool:
    try:
        fval = float(val)
    except (TypeError, ValueError):
        return True
    return (not math.isfinite(fval)) or fval < min_val or fval > max_val


def evaluate_smoke_results(
    responses: list[dict[str, Any]],
    config: FastPathConfig,
) -> SmokeTestEvaluation:
    # Đánh giá Post-Reload Smoke Test theo ngưỡng lỗi tuyệt đối (>= 1 lỗi chặn ngay).
    if not responses:
        return SmokeTestEvaluation(
            breached=True,
            total_requests=0,
            errors_5xx=0,
            invalid_outputs=0,
            p95_latency_ms=0.0,
            reasons=["Smoke test không có request nào được thực thi."],
        )

    errors_5xx = 0
    invalid_outputs = 0
    latencies_ms: list[float] = []

    for item in responses:
        code = int(item.get("status_code", 0))
        latencies_ms.append(float(item.get("latency_ms", 0.0)))
        if code == 0 or code >= 500:
            errors_5xx += 1
            continue
        preds = item.get("predictions")
        if not isinstance(preds, list) or not preds:
            invalid_outputs += 1
            continue
        invalid_outputs += sum(
            1
            for pred in preds
            if _is_prediction_invalid(pred, config.invalid_min_value, config.invalid_max_value)
        )

    p95_ms = float(np.percentile(latencies_ms, 95))
    reasons: list[str] = []
    if errors_5xx >= 1:
        reasons.append(f"Smoke test gặp {errors_5xx} lỗi HTTP 5xx/kết nối (>= 1)")
    if invalid_outputs >= 1:
        reasons.append(
            f"Smoke test có {invalid_outputs} dự báo bất thường "
            f"(NaN/Inf/<{config.invalid_min_value}/>{config.invalid_max_value})"
        )
    if p95_ms > config.p95_latency_ms + 1e-9:
        reasons.append(f"Smoke test P95 latency {p95_ms:.1f}ms > {config.p95_latency_ms:.1f}ms")

    return SmokeTestEvaluation(
        breached=bool(reasons),
        total_requests=len(responses),
        errors_5xx=errors_5xx,
        invalid_outputs=invalid_outputs,
        p95_latency_ms=p95_ms,
        reasons=reasons,
    )


def evaluate_fast_path_snapshot(
    snapshot: FastPathMetricsSnapshot,
    config: FastPathConfig,
    current_streak: int = 0,
) -> FastPathEvaluation:
    # Đánh giá snapshot Fast Path Live kèm lớp lọc min_requests và đếm vi phạm liên tiếp.
    if snapshot.total_requests < config.min_requests:
        return FastPathEvaluation(
            breached=False,
            insufficient_traffic=True,
            breach_streak=0,
            should_trigger=False,
            reasons=[
                f"Chưa đủ lưu lượng: {snapshot.total_requests:.0f} "
                f"< min_requests ({config.min_requests}) trong cửa sổ {config.window}."
            ],
            snapshot=snapshot,
        )

    tol = 1e-9
    reasons: list[str] = []
    checks = (
        (snapshot.p95_latency_ms, config.p95_latency_ms, "P95 latency", "ms"),
        (snapshot.error_5xx_rate_pct, config.error_5xx_rate_pct, "HTTP 5xx rate", "%"),
        (
            snapshot.invalid_output_rate_pct,
            config.invalid_output_rate_pct,
            "Invalid output rate",
            "%",
        ),
    )
    for actual, limit, label, unit in checks:
        if math.isfinite(actual) and actual > limit + tol:
            reasons.append(f"{label} {actual:.2f}{unit} > {limit:.2f}{unit}")

    breached = bool(reasons)
    streak = (current_streak + 1) if breached else 0
    return FastPathEvaluation(
        breached=breached,
        insufficient_traffic=False,
        breach_streak=streak,
        should_trigger=breached and streak >= max(1, config.consecutive_breaches),
        reasons=reasons,
        snapshot=snapshot,
    )


def resolve_slow_path_thresholds(
    config: SlowPathConfig,
    champion_metrics: dict[str, float] | None = None,
) -> dict[str, float]:
    # Xác định ngưỡng Slow Path (cố định hoặc nhân động từ @champion).
    mae_thr, rmse_thr = config.mae_threshold, config.rmse_threshold
    if config.dynamic_thresholds and champion_metrics:
        if champion_metrics.get("mae", 0.0) > 0:
            mae_thr = round(float(champion_metrics["mae"]) * config.mae_multiplier, 4)
        if champion_metrics.get("rmse", 0.0) > 0:
            rmse_thr = round(float(champion_metrics["rmse"]) * config.rmse_multiplier, 4)
    return {
        "mae": float(mae_thr),
        "rmse": float(rmse_thr),
        "abs_bias": float(config.abs_bias_threshold),
    }


def _attach_persistence_error(work: pd.DataFrame, true_col: str | None = None) -> pd.DataFrame:
    # Chỉ đọc các cột Persistence tường minh (không dùng 'pm25_lag_1h' vì trong Feature Table
    # CONTRACTS.md §1.2 đó là mốc t-1h, tức trễ 2h so với target_time = t+1h).
    if "error_persistence" in work.columns:
        work["persistence_signed_error"] = pd.to_numeric(work["error_persistence"], errors="coerce")
        return work

    resolved_true = true_col
    if resolved_true is None:
        for candidate_true in ("y_true", "actual", "pm25_actual", "target_actual"):
            if candidate_true in work.columns:
                resolved_true = candidate_true
                break

    if resolved_true is None:
        return work

    for pers_col in (
        "y_pred_persistence",
        "persistence_prediction",
        "baseline_prediction",
    ):
        if pers_col in work.columns:
            work["persistence_signed_error"] = pd.to_numeric(
                work[pers_col], errors="coerce"
            ) - pd.to_numeric(work[resolved_true], errors="coerce")
            return work

    return work


def _extract_error_columns(df: pd.DataFrame) -> pd.DataFrame:
    if "station_id" not in df.columns or "event_time" not in df.columns:
        raise ValueError("Dữ liệu Slow Path bắt buộc có cột 'station_id' và 'event_time'.")

    work = df.copy()
    if "error_serving" in work.columns:
        work["signed_error"] = pd.to_numeric(work["error_serving"], errors="coerce")
        work["abs_error"] = (
            pd.to_numeric(work["absolute_error_serving"], errors="coerce")
            if "absolute_error_serving" in work.columns
            else work["signed_error"].abs()
        )
        work["sq_error"] = (
            pd.to_numeric(work["squared_error_serving"], errors="coerce")
            if "squared_error_serving" in work.columns
            else work["signed_error"] ** 2
        )
        return _attach_persistence_error(work)

    for true_col, pred_col in (
        ("y_true", "y_pred"),
        ("actual", "prediction"),
        ("pm25_actual", "pm25_pred"),
        ("target_actual", "prediction"),
    ):
        if true_col in work.columns and pred_col in work.columns:
            signed = pd.to_numeric(work[pred_col], errors="coerce") - pd.to_numeric(
                work[true_col], errors="coerce"
            )
            work["signed_error"] = signed
            work["abs_error"] = signed.abs()
            work["sq_error"] = signed**2
            return _attach_persistence_error(work, true_col=true_col)

    raise ValueError(
        "Thiếu cột sai số/dự báo: cần 'error_serving' hoặc cặp ('y_true', 'y_pred') / ('actual', 'prediction')."
    )


def evaluate_slow_path_df(
    df: pd.DataFrame,
    config: SlowPathConfig,
    champion_metrics: dict[str, float] | None = None,
) -> SlowPathEvaluation:
    # Tính Rolling 24h theo từng trạm và kiểm tra vi phạm kéo dài >= sustained_hours.
    thresholds = resolve_slow_path_thresholds(config, champion_metrics)
    if df.empty:
        return SlowPathEvaluation(breached=False, thresholds_used=thresholds)

    work = _extract_error_columns(df)
    work["event_time"] = pd.to_datetime(work["event_time"], utc=True, errors="coerce")
    work = work.dropna(subset=["station_id", "event_time", "abs_error", "sq_error", "signed_error"])
    work = work.sort_values(["station_id", "event_time"]).reset_index(drop=True)
    if work.empty:
        return SlowPathEvaluation(breached=False, thresholds_used=thresholds)

    win, min_p, sus = (
        config.rolling_window_hours,
        config.min_periods,
        max(1, config.sustained_hours),
    )
    by_st = work.groupby("station_id")
    work["rolling_mae"] = (
        by_st["abs_error"].rolling(win, min_periods=min_p).mean().reset_index(level=0, drop=True)
    )
    work["rolling_rmse"] = np.sqrt(
        by_st["sq_error"].rolling(win, min_periods=min_p).mean().reset_index(level=0, drop=True)
    )
    work["rolling_abs_bias"] = (
        by_st["signed_error"]
        .rolling(win, min_periods=min_p)
        .mean()
        .abs()
        .reset_index(level=0, drop=True)
    )
    has_persistence = (
        "persistence_signed_error" in work.columns
        and work["persistence_signed_error"].notna().any()
    )
    pers_mult = max(1.0, float(config.persistence_margin_multiplier))
    if has_persistence:
        work["persistence_abs_error"] = work["persistence_signed_error"].abs()
        work["persistence_sq_error"] = work["persistence_signed_error"] ** 2
        by_st_pers = work.groupby("station_id")
        work["rolling_persistence_mae"] = (
            by_st_pers["persistence_abs_error"]
            .rolling(win, min_periods=min_p)
            .mean()
            .reset_index(level=0, drop=True)
        )
        work["rolling_persistence_rmse"] = np.sqrt(
            by_st_pers["persistence_sq_error"]
            .rolling(win, min_periods=min_p)
            .mean()
            .reset_index(level=0, drop=True)
        )
        work["rolling_persistence_abs_bias"] = (
            by_st_pers["persistence_signed_error"]
            .rolling(win, min_periods=min_p)
            .mean()
            .abs()
            .reset_index(level=0, drop=True)
        )
        work["mae_limit"] = np.maximum(
            thresholds["mae"],
            work["rolling_persistence_mae"].fillna(0.0) * pers_mult,
        )
        work["rmse_limit"] = np.maximum(
            thresholds["rmse"],
            work["rolling_persistence_rmse"].fillna(0.0) * pers_mult,
        )
        work["bias_limit"] = (
            work["rolling_persistence_abs_bias"].fillna(0.0) + thresholds["abs_bias"]
        )
    else:
        work["rolling_persistence_mae"] = np.nan
        work["rolling_persistence_rmse"] = np.nan
        work["rolling_persistence_abs_bias"] = np.nan
        work["mae_limit"] = thresholds["mae"]
        work["rmse_limit"] = thresholds["rmse"]
        work["bias_limit"] = thresholds["abs_bias"]

    tol = 1e-9
    work["mae_breach"] = work["rolling_mae"] > work["mae_limit"] + tol
    work["rmse_breach"] = work["rolling_rmse"] > work["rmse_limit"] + tol
    work["bias_breach"] = work["rolling_abs_bias"] > work["bias_limit"] + tol
    work["hour_breach"] = (work["mae_breach"] | work["rmse_breach"] | work["bias_breach"]).astype(
        int
    )
    work["sustained_breach"] = (
        work.groupby("station_id")["hour_breach"]
        .rolling(sus, min_periods=sus)
        .sum()
        .reset_index(level=0, drop=True)
        >= sus
    )

    eval_slice = (
        work.groupby("station_id", as_index=False).tail(1) if config.check_latest_only else work
    )
    breached_rows = eval_slice[eval_slice["sustained_breach"]]
    max_mae = (
        float(eval_slice["rolling_mae"].max()) if eval_slice["rolling_mae"].notna().any() else None
    )
    max_rmse = (
        float(eval_slice["rolling_rmse"].max())
        if eval_slice["rolling_rmse"].notna().any()
        else None
    )
    max_bias = (
        float(eval_slice["rolling_abs_bias"].max())
        if eval_slice["rolling_abs_bias"].notna().any()
        else None
    )

    if breached_rows.empty:
        return SlowPathEvaluation(
            breached=False,
            max_rolling_mae=max_mae,
            max_rolling_rmse=max_rmse,
            max_rolling_abs_bias=max_bias,
            thresholds_used=thresholds,
        )

    reasons: list[str] = []
    if bool(breached_rows["mae_breach"].any()):
        mae_rows = breached_rows[breached_rows["mae_breach"]]
        if has_persistence and mae_rows["rolling_persistence_mae"].notna().any():
            excess = mae_rows["rolling_mae"] - mae_rows["mae_limit"]
            worst_row = mae_rows.loc[excess.idxmax()]
            pers_mae = float(worst_row["rolling_persistence_mae"])
            reasons.append(
                f"Rolling {win}h MAE={float(worst_row['rolling_mae']):.2f} "
                f"> max({thresholds['mae']:.2f}, {pers_mult:.2f}*MAE_persistence={pers_mae * pers_mult:.2f}) "
                f"µg/m³ (>={sus}h)"
            )
        else:
            reasons.append(
                f"Rolling {win}h MAE={float(mae_rows['rolling_mae'].max()):.2f} "
                f"> {thresholds['mae']:.2f} µg/m³ (>={sus}h)"
            )

    if bool(breached_rows["rmse_breach"].any()):
        rmse_rows = breached_rows[breached_rows["rmse_breach"]]
        if has_persistence and rmse_rows["rolling_persistence_rmse"].notna().any():
            excess = rmse_rows["rolling_rmse"] - rmse_rows["rmse_limit"]
            worst_row = rmse_rows.loc[excess.idxmax()]
            pers_rmse = float(worst_row["rolling_persistence_rmse"])
            reasons.append(
                f"Rolling {win}h RMSE={float(worst_row['rolling_rmse']):.2f} "
                f"> max({thresholds['rmse']:.2f}, {pers_mult:.2f}*RMSE_persistence={pers_rmse * pers_mult:.2f}) "
                f"µg/m³ (>={sus}h)"
            )
        else:
            reasons.append(
                f"Rolling {win}h RMSE={float(rmse_rows['rolling_rmse'].max()):.2f} "
                f"> {thresholds['rmse']:.2f} µg/m³ (>={sus}h)"
            )

    if bool(breached_rows["bias_breach"].any()):
        bias_rows = breached_rows[breached_rows["bias_breach"]]
        if has_persistence and bias_rows["rolling_persistence_abs_bias"].notna().any():
            excess = bias_rows["rolling_abs_bias"] - bias_rows[
                "rolling_persistence_abs_bias"
            ].fillna(0.0)
            worst_row = bias_rows.loc[excess.idxmax()]
            pers_val = float(worst_row["rolling_persistence_abs_bias"])
            reasons.append(
                f"|Rolling {win}h Bias|={float(worst_row['rolling_abs_bias']):.2f} "
                f"> |Bias_persistence| ({pers_val:.2f}) + {thresholds['abs_bias']:.2f} "
                f"µg/m³ (>={sus}h)"
            )
        else:
            reasons.append(
                f"|Rolling {win}h Bias|={float(bias_rows['rolling_abs_bias'].max()):.2f} "
                f"> {thresholds['abs_bias']:.2f} µg/m³ (>={sus}h)"
            )

    return SlowPathEvaluation(
        breached=True,
        breach_stations=sorted({str(s) for s in breached_rows["station_id"].tolist()}),
        breach_event_time=parse_utc_timestamp(breached_rows["event_time"].max()),
        breach_sample_index=len(work),
        max_rolling_mae=max_mae,
        max_rolling_rmse=max_rmse,
        max_rolling_abs_bias=max_bias,
        thresholds_used=thresholds,
        reasons=reasons,
    )


def decide_slow_path_action(
    breach_event_time: datetime,
    promoted_at: datetime | None,
    bake_window_hours: float = DEFAULT_BAKE_WINDOW_HOURS,
) -> tuple[str, float | None]:
    # Trong <= 72h Bake Window -> ROLLBACK; ngoài > 72h -> EMIT_DRIFT_EVENT.
    breach_utc = parse_utc_timestamp(breach_event_time)
    promoted_utc = parse_utc_timestamp(promoted_at)
    if breach_utc is None or promoted_utc is None:
        return "EMIT_DRIFT_EVENT", None
    elapsed_hours = (breach_utc - promoted_utc).total_seconds() / 3600.0
    action = "ROLLBACK" if elapsed_hours <= bake_window_hours + 1e-9 else "EMIT_DRIFT_EVENT"
    return action, elapsed_hours


def build_drift_event(
    model_name: str,
    model_version: str,
    event_timestamp: datetime,
    sample_index: int = 0,
    stream_id: str = "pm25_serving",
    detector: str = "mae_threshold",
    drift_type: str = "concept_drift",
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    # Tạo Drift Event chuẩn CONTRACTS.md §6.1 & tương thích RetrainingRequest của Nhi (UTC).
    ts_utc = parse_utc_timestamp(event_timestamp) or datetime.now(timezone.utc)
    ts_iso = ts_utc.isoformat()
    payload: dict[str, Any] = {
        "event_id": f"{stream_id}|{detector}|drift_detected|{sample_index}",
        "event_type": "drift_detected",
        "model_name": model_name,
        "model_version": str(model_version),
        "detector": detector,
        "drift_type": drift_type,
        "timestamp": ts_iso,
        "trigger_retraining": True,
        "trigger_type": "drift",
        "requested_at": ts_iso,
    }
    if details:
        payload["details"] = details
    return payload
