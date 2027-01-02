# Cấu hình, ngữ cảnh chạy và kết quả dữ liệu cho Rollback Watchdog.

import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from scripts.rollback_champion import (
    DEFAULT_COOLDOWN_MINUTES,
    DEFAULT_PREVIOUS_ALIAS,
    RollbackResult,
)

# Hằng số chung
TAG_PROMOTED_AT = "promoted_at"
EVENT_MODEL_PROMOTION = "MODEL_PROMOTION"

# Mặc định Fast Path (cấu hình qua env/CLI để thực nghiệm Outstanding Issue #4)
DEFAULT_P95_LATENCY_MS = 500.0
DEFAULT_ERROR_5XX_PCT = 1.0
DEFAULT_INVALID_OUTPUT_PCT = 0.1
DEFAULT_INVALID_MIN_VALUE = 0.0
DEFAULT_INVALID_MAX_VALUE = 1000.0
DEFAULT_FAST_WINDOW = "5m"
DEFAULT_FAST_MIN_REQUESTS = 20
DEFAULT_FAST_CONSECUTIVE_BREACHES = 3
DEFAULT_FAST_POLL_INTERVAL_SEC = 30
DEFAULT_SMOKE_MAX_SAMPLES = 20
DEFAULT_SMOKE_TIMEOUT_SEC = 10

# Mặc định Slow Path hiệu chuẩn trên 102,298 mẫu (PR #40 - scripts/backtest_rollback.py)
DEFAULT_SLOW_MAE_THRESHOLD = 22.55
DEFAULT_SLOW_RMSE_THRESHOLD = 38.25
DEFAULT_SLOW_BIAS_THRESHOLD = 8.00
DEFAULT_SLOW_MAE_MULTIPLIER = 2.50
DEFAULT_SLOW_RMSE_MULTIPLIER = 2.20
DEFAULT_SLOW_PERSISTENCE_MARGIN_MULTIPLIER = 1.05
DEFAULT_ROLLING_WINDOW_HOURS = 24
DEFAULT_ROLLING_MIN_PERIODS = 12
DEFAULT_SUSTAINED_HOURS = 3
DEFAULT_BAKE_WINDOW_HOURS = 72.0

# Tên metric Prometheus mặc định (ghi đè qua env để khớp OTel Collector của Phú)
DEFAULT_PROM_REQUESTS_METRIC = "model_predictions_total"
DEFAULT_PROM_REQUESTS_COUNT_METRIC = "model_prediction_duration_seconds_count"
DEFAULT_PROM_LATENCY_BUCKET_METRIC = "model_prediction_duration_seconds_bucket"
DEFAULT_PROM_ERRORS_METRIC = "model_prediction_errors_total"
DEFAULT_PROM_INVALID_METRIC = "model_prediction_invalid_total"

SMOKE_FEATURE_COLUMNS = (
    "station_id",
    "pm25_ug_m3",
    "pm25_lag_1h",
    "pm25_lag_3h",
    "pm25_lag_24h",
    "pm25_rolling_mean_3h",
    "pm25_rolling_mean_24h",
    "temperature_c",
    "relative_humidity_pct",
    "wind_speed_m_s",
    "wind_direction_deg",
    "precipitation_mm",
    "hour",
    "weekday",
    "month",
)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


@dataclass
class FastPathConfig:
    # Cấu hình Fast Path (Smoke Test & Prometheus Live Polling).

    p95_latency_ms: float = DEFAULT_P95_LATENCY_MS
    error_5xx_rate_pct: float = DEFAULT_ERROR_5XX_PCT
    invalid_output_rate_pct: float = DEFAULT_INVALID_OUTPUT_PCT
    invalid_min_value: float = DEFAULT_INVALID_MIN_VALUE
    invalid_max_value: float = DEFAULT_INVALID_MAX_VALUE
    window: str = DEFAULT_FAST_WINDOW
    min_requests: int = DEFAULT_FAST_MIN_REQUESTS
    consecutive_breaches: int = DEFAULT_FAST_CONSECUTIVE_BREACHES
    poll_interval_sec: int = DEFAULT_FAST_POLL_INTERVAL_SEC
    smoke_max_samples: int = DEFAULT_SMOKE_MAX_SAMPLES
    smoke_timeout_sec: int = DEFAULT_SMOKE_TIMEOUT_SEC
    requests_metric: str = DEFAULT_PROM_REQUESTS_METRIC
    request_count_metric: str = DEFAULT_PROM_REQUESTS_COUNT_METRIC
    latency_bucket_metric: str = DEFAULT_PROM_LATENCY_BUCKET_METRIC
    errors_5xx_metric: str = DEFAULT_PROM_ERRORS_METRIC
    invalid_outputs_metric: str = DEFAULT_PROM_INVALID_METRIC
    metric_selector: str = ""

    @classmethod
    def from_env(cls) -> "FastPathConfig":
        # Nạp cấu hình Fast Path và tên metric PromQL từ biến môi trường.
        return cls(
            p95_latency_ms=float(os.getenv("FAST_PATH_P95_MS", str(DEFAULT_P95_LATENCY_MS))),
            error_5xx_rate_pct=float(os.getenv("FAST_PATH_5XX_PCT", str(DEFAULT_ERROR_5XX_PCT))),
            invalid_output_rate_pct=float(
                os.getenv("FAST_PATH_INVALID_PCT", str(DEFAULT_INVALID_OUTPUT_PCT))
            ),
            window=os.getenv("FAST_PATH_WINDOW", DEFAULT_FAST_WINDOW),
            min_requests=int(os.getenv("FAST_PATH_MIN_REQUESTS", str(DEFAULT_FAST_MIN_REQUESTS))),
            consecutive_breaches=int(
                os.getenv("FAST_PATH_CONSECUTIVE_BREACHES", str(DEFAULT_FAST_CONSECUTIVE_BREACHES))
            ),
            poll_interval_sec=int(
                os.getenv("FAST_PATH_POLL_INTERVAL_SEC", str(DEFAULT_FAST_POLL_INTERVAL_SEC))
            ),
            smoke_max_samples=int(os.getenv("SMOKE_MAX_SAMPLES", str(DEFAULT_SMOKE_MAX_SAMPLES))),
            smoke_timeout_sec=int(os.getenv("SMOKE_TIMEOUT_SEC", str(DEFAULT_SMOKE_TIMEOUT_SEC))),
            requests_metric=os.getenv(
                "PROM_METRIC_PREDICTIONS_TOTAL", DEFAULT_PROM_REQUESTS_METRIC
            ),
            request_count_metric=os.getenv(
                "PROM_METRIC_REQUESTS_COUNT", DEFAULT_PROM_REQUESTS_COUNT_METRIC
            ),
            latency_bucket_metric=os.getenv(
                "PROM_METRIC_LATENCY_BUCKET", DEFAULT_PROM_LATENCY_BUCKET_METRIC
            ),
            errors_5xx_metric=os.getenv("PROM_METRIC_ERRORS_TOTAL", DEFAULT_PROM_ERRORS_METRIC),
            invalid_outputs_metric=os.getenv(
                "PROM_METRIC_INVALID_TOTAL", DEFAULT_PROM_INVALID_METRIC
            ),
            metric_selector=os.getenv("PROM_METRIC_SELECTOR", ""),
        )


@dataclass
class SlowPathConfig:
    # Cấu hình Slow Path (Rolling 24h theo trạm & Bake Window 72h).

    mae_threshold: float = DEFAULT_SLOW_MAE_THRESHOLD
    rmse_threshold: float = DEFAULT_SLOW_RMSE_THRESHOLD
    abs_bias_threshold: float = DEFAULT_SLOW_BIAS_THRESHOLD
    dynamic_thresholds: bool = False
    mae_multiplier: float = DEFAULT_SLOW_MAE_MULTIPLIER
    rmse_multiplier: float = DEFAULT_SLOW_RMSE_MULTIPLIER
    persistence_margin_multiplier: float = DEFAULT_SLOW_PERSISTENCE_MARGIN_MULTIPLIER
    rolling_window_hours: int = DEFAULT_ROLLING_WINDOW_HOURS
    min_periods: int = DEFAULT_ROLLING_MIN_PERIODS
    sustained_hours: int = DEFAULT_SUSTAINED_HOURS
    bake_window_hours: float = DEFAULT_BAKE_WINDOW_HOURS
    check_latest_only: bool = True

    @classmethod
    def from_env(cls) -> "SlowPathConfig":
        # Nạp cấu hình Slow Path từ biến môi trường.
        return cls(
            mae_threshold=float(
                os.getenv("SLOW_PATH_MAE_THRESHOLD", str(DEFAULT_SLOW_MAE_THRESHOLD))
            ),
            rmse_threshold=float(
                os.getenv("SLOW_PATH_RMSE_THRESHOLD", str(DEFAULT_SLOW_RMSE_THRESHOLD))
            ),
            abs_bias_threshold=float(
                os.getenv("SLOW_PATH_BIAS_THRESHOLD", str(DEFAULT_SLOW_BIAS_THRESHOLD))
            ),
            persistence_margin_multiplier=float(
                os.getenv(
                    "SLOW_PATH_PERSISTENCE_MARGIN_MULTIPLIER",
                    str(DEFAULT_SLOW_PERSISTENCE_MARGIN_MULTIPLIER),
                )
            ),
            bake_window_hours=float(
                os.getenv("ROLLBACK_BAKE_WINDOW_HOURS", str(DEFAULT_BAKE_WINDOW_HOURS))
            ),
        )


@dataclass
class WatchdogContext:
    # Ngữ cảnh dùng chung cho mọi nhánh kiểm tra (loại bỏ lặp tham số).

    model_name: str = "pm25_forecasting"
    alias: str = "champion"
    previous_alias: str = DEFAULT_PREVIOUS_ALIAS
    serving_url: str = "http://localhost:8000"
    prometheus_url: str = "http://localhost:9090"
    trigger_reload: bool = True
    cooldown_minutes: int = DEFAULT_COOLDOWN_MINUTES
    force: bool = False
    dry_run: bool = False
    admin_token: str | None = None
    rollback_audit_file: Path | None = None
    watchdog_audit_file: Path | None = None
    promotion_audit_file: Path | None = None
    drift_event_file: Path | None = None

    def resolved_watchdog_audit(self) -> Path:
        return self.watchdog_audit_file or (repo_root() / "logs" / "watchdog_audit.jsonl")

    def resolved_promotion_audit(self) -> Path:
        return self.promotion_audit_file or (repo_root() / "logs" / "promotion_audit.jsonl")

    def resolved_drift_events(self) -> Path:
        return self.drift_event_file or (repo_root() / "logs" / "drift_events.jsonl")


@dataclass
class SmokeTestEvaluation:
    breached: bool
    total_requests: int
    errors_5xx: int
    invalid_outputs: int
    p95_latency_ms: float
    reasons: list[str] = field(default_factory=list)


@dataclass
class FastPathMetricsSnapshot:
    total_requests: float
    p95_latency_ms: float
    error_5xx_rate_pct: float
    invalid_output_rate_pct: float
    queried_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    missing_metrics: list[str] = field(default_factory=list)
    queries: dict[str, str] = field(default_factory=dict)


@dataclass
class FastPathEvaluation:
    breached: bool
    insufficient_traffic: bool
    breach_streak: int
    should_trigger: bool
    reasons: list[str] = field(default_factory=list)
    snapshot: FastPathMetricsSnapshot | None = None


@dataclass
class SlowPathEvaluation:
    breached: bool
    breach_stations: list[str] = field(default_factory=list)
    breach_event_time: datetime | None = None
    breach_sample_index: int = 0
    max_rolling_mae: float | None = None
    max_rolling_rmse: float | None = None
    max_rolling_abs_bias: float | None = None
    thresholds_used: dict[str, float] = field(default_factory=dict)
    reasons: list[str] = field(default_factory=list)


@dataclass
class WatchdogDecision:
    action: str
    path: str
    model_name: str
    champion_version: str | None = None
    reason: str = ""
    dry_run: bool = False
    rollback_result: RollbackResult | None = None
    drift_event: dict[str, Any] | None = None
    details: dict[str, Any] = field(default_factory=dict)
