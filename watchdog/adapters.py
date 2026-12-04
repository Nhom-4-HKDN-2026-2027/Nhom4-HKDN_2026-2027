# I/O Adapters & Audit Guardrails cho Watchdog (Prometheus, Serving HTTP, MLflow, JSONL).

import json
import math
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from mlflow.tracking import MlflowClient

from watchdog.evaluators import build_fast_path_promql, evaluate_smoke_results, parse_utc_timestamp
from watchdog.models import (
    EVENT_MODEL_PROMOTION,
    SMOKE_FEATURE_COLUMNS,
    TAG_PROMOTED_AT,
    FastPathConfig,
    FastPathMetricsSnapshot,
    SmokeTestEvaluation,
)


def append_jsonl(record: dict[str, Any], target_file: Path, dry_run: bool = False) -> bool:
    # Ghi nối thêm một bản ghi JSONL (bỏ qua ghi đĩa khi dry_run=True).
    if dry_run:
        return True
    try:
        target_file.parent.mkdir(parents=True, exist_ok=True)
        with open(target_file, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        return True
    except Exception as ex:
        print(f"[!] Cảnh báo: Không thể ghi file log {target_file}: {ex}")
        return False


def _iter_jsonl_reversed(target_file: Path) -> list[dict[str, Any]]:
    if not target_file.exists():
        return []
    try:
        lines = target_file.read_text(encoding="utf-8").splitlines()
    except Exception:
        return []
    records: list[dict[str, Any]] = []
    for line in reversed(lines):
        raw = line.strip()
        if not raw:
            continue
        try:
            records.append(json.loads(raw))
        except json.JSONDecodeError:
            continue
    return records


def read_promoted_at_from_audit(
    model_name: str,
    champion_version: str | None = None,
    audit_file: Path | None = None,
) -> datetime | None:
    # Đọc mốc promoted_at gần nhất từ promotion_audit.jsonl.
    # Lọc chặt event == 'MODEL_PROMOTION' và dry_run == False để không đọc nhầm
    # bản ghi PROMOTION_COMPENSATION từ nhánh feat/promotion-compensation.
    if audit_file is None:
        return None
    for rec in _iter_jsonl_reversed(audit_file):
        if rec.get("event") != EVENT_MODEL_PROMOTION or rec.get("dry_run"):
            continue
        if rec.get("model_name") != model_name:
            continue
        if champion_version is not None and str(rec.get("promoted_version")) != str(
            champion_version
        ):
            continue
        parsed = parse_utc_timestamp(rec.get("timestamp"))
        if parsed is not None:
            return parsed
    return None


def get_champion_info(
    client: MlflowClient,
    model_name: str,
    alias: str = "champion",
    promotion_audit_file: Path | None = None,
    promoted_at_override: str | datetime | None = None,
) -> tuple[str | None, datetime | None, dict[str, float] | None]:
    # Lấy (version, promoted_at_utc, run_metrics) của @champion hiện tại.
    override_dt = parse_utc_timestamp(promoted_at_override)
    try:
        champ_ver = client.get_model_version_by_alias(name=model_name, alias=alias)
    except Exception:
        return None, override_dt, None

    ver_str = str(champ_ver.version)
    tags = getattr(champ_ver, "tags", None) or {}
    promoted_at = (
        override_dt
        or parse_utc_timestamp(tags.get(TAG_PROMOTED_AT))
        or read_promoted_at_from_audit(model_name, ver_str, promotion_audit_file)
        or parse_utc_timestamp(getattr(champ_ver, "creation_timestamp", None))
    )

    run_metrics: dict[str, float] | None = None
    run_id = getattr(champ_ver, "run_id", None)
    if run_id:
        try:
            m = client.get_run(run_id).data.metrics
            if "mae" in m and "rmse" in m:
                run_metrics = {"mae": float(m["mae"]), "rmse": float(m["rmse"])}
        except Exception:
            run_metrics = None

    return ver_str, promoted_at, run_metrics


def has_incident_already_rolled_back(
    model_name: str,
    current_champion_version: str | None,
    watchdog_audit_file: Path,
) -> bool:
    # Incident Circuit Breaker: tối đa 1 lần auto-rollback trên cùng 1 sự cố.
    if current_champion_version is None:
        return False
    for rec in _iter_jsonl_reversed(watchdog_audit_file):
        if rec.get("dry_run") or rec.get("model_name") != model_name:
            continue
        event = rec.get("event")
        if event == "WATCHDOG_CHECK_OK":
            return False
        if event == "WATCHDOG_ROLLBACK":
            return str(rec.get("to_version")) == str(current_champion_version)
    return False


def _query_prometheus_scalar(
    prometheus_url: str,
    promql: str,
    timeout: int = 5,
    retries: int = 2,
) -> tuple[float | None, bool]:
    url = f"{prometheus_url.rstrip('/')}/api/v1/query?{urllib.parse.urlencode({'query': promql})}"
    last_exc: Exception | None = None
    payload: dict[str, Any] | None = None
    for attempt in range(retries + 1):
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            break
        except Exception as exc:
            last_exc = exc
            if attempt < retries:
                time.sleep(0.5)
    if payload is None:
        assert last_exc is not None
        raise last_exc
    if payload.get("status") != "success":
        raise RuntimeError(f"Prometheus trả lỗi cho query '{promql}': {payload}")
    result = payload.get("data", {}).get("result", [])
    if not result:
        return None, False
    val_pair = result[0].get("value")
    if not isinstance(val_pair, list) or len(val_pair) < 2:
        return None, False
    raw_val = float(val_pair[1])
    return (raw_val, True) if math.isfinite(raw_val) else (None, False)


def query_prometheus_fast_metrics(
    prometheus_url: str,
    config: FastPathConfig,
    timeout: int = 5,
    now: datetime | None = None,
) -> FastPathMetricsSnapshot:
    # Lấy ảnh chụp Fast Path từ Prometheus bằng các tên metric cấu hình được.
    queries = build_fast_path_promql(config)
    missing: list[str] = []
    values: dict[str, float] = {}

    for key, metric_name in (
        ("total_requests", config.requests_metric),
        ("http_requests_ok", config.request_count_metric),
        ("p95_latency_ms", config.latency_bucket_metric),
        ("errors_5xx_count", config.errors_5xx_metric),
        ("invalid_outputs_count", config.invalid_outputs_metric),
    ):
        val, ok = _query_prometheus_scalar(prometheus_url, queries[key], timeout=timeout)
        if not ok or val is None:
            missing.append(metric_name)
            values[key] = 0.0
        else:
            values[key] = float(val)

    total_preds = values["total_requests"]
    http_req_ok = values["http_requests_ok"]
    err_5xx = values["errors_5xx_count"]
    # Tách mẫu số: 5xx chia theo số HTTP request (không bị pha loãng khi gọi batch),
    # còn invalid output chia theo số prediction. Fallback về total_preds nếu chưa có histogram count.
    http_req_total = (http_req_ok + err_5xx) if (http_req_ok > 0 or err_5xx > 0) else total_preds
    err_pct = (err_5xx / http_req_total * 100.0) if http_req_total > 0 else 0.0
    inv_denom = total_preds if total_preds > 0 else http_req_total
    inv_pct = (values["invalid_outputs_count"] / inv_denom * 100.0) if inv_denom > 0 else 0.0

    return FastPathMetricsSnapshot(
        total_requests=http_req_total,
        p95_latency_ms=values["p95_latency_ms"],
        error_5xx_rate_pct=err_pct,
        invalid_output_rate_pct=inv_pct,
        queried_at=parse_utc_timestamp(now) or datetime.now(timezone.utc),
        missing_metrics=missing,
        queries=queries,
    )


def load_dataframe(data_path: Path) -> pd.DataFrame:
    # Đọc CSV hoặc Parquet từ đĩa.
    if not data_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {data_path}")
    return (
        pd.read_parquet(data_path)
        if data_path.suffix.lower() == ".parquet"
        else pd.read_csv(data_path)
    )


def load_smoke_payloads(data_path: Path, max_samples: int = 20) -> list[dict[str, Any]]:
    # Nạp batch mẫu chuẩn gửi Post-Reload Smoke Test tới POST /predict.
    df = load_dataframe(data_path).copy()
    if "event_time" in df.columns:
        parsed_time = pd.to_datetime(df["event_time"], utc=True, errors="coerce")
        if "hour" not in df.columns:
            df["hour"] = parsed_time.dt.hour
        if "weekday" not in df.columns:
            df["weekday"] = parsed_time.dt.weekday
        if "month" not in df.columns:
            df["month"] = parsed_time.dt.month
        if "station_id" in df.columns:
            df["_parsed_event_time"] = parsed_time
            df = df.sort_values(["station_id", "_parsed_event_time"]).drop(
                columns=["_parsed_event_time"]
            )
    if "station_id" in df.columns and "pm25_ug_m3" in df.columns:
        by_st = df.groupby("station_id")["pm25_ug_m3"]
        for lag_h in (1, 3, 24):
            col = f"pm25_lag_{lag_h}h"
            if col not in df.columns:
                df[col] = by_st.shift(lag_h)
    cols = [c for c in SMOKE_FEATURE_COLUMNS if c in df.columns]
    if not cols:
        raise ValueError(f"File {data_path} không có cột feature hợp lệ cho Smoke Test.")
    sample_df = df[cols].dropna().head(max_samples)
    for cal_col in ("hour", "weekday", "month"):
        if cal_col in sample_df.columns:
            sample_df[cal_col] = sample_df[cal_col].astype(int)
    return [{"features": [row.to_dict()]} for _, row in sample_df.iterrows()]


def run_serving_smoke_test(
    serving_url: str,
    payloads: list[dict[str, Any]],
    config: FastPathConfig,
) -> SmokeTestEvaluation:
    # Gửi batch Smoke Test tới POST /predict của Serving API và đánh giá ngưỡng tuyệt đối.
    predict_url = f"{serving_url.rstrip('/')}/predict"
    responses: list[dict[str, Any]] = []

    for payload in payloads:
        req = urllib.request.Request(
            predict_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=config.smoke_timeout_sec) as resp:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                data = json.loads(resp.read().decode("utf-8"))
                responses.append(
                    {
                        "status_code": resp.status,
                        "latency_ms": dt_ms,
                        "predictions": data.get("predictions", []),
                    }
                )
        except urllib.error.HTTPError as err:
            responses.append(
                {
                    "status_code": err.code,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "predictions": [],
                }
            )
        except Exception:
            responses.append(
                {
                    "status_code": 0,
                    "latency_ms": (time.perf_counter() - t0) * 1000.0,
                    "predictions": [],
                }
            )

    return evaluate_smoke_results(responses, config)
