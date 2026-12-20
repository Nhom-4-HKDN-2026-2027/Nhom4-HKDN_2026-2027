import logging
import os

from opentelemetry import metrics
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource

logger = logging.getLogger(__name__)

# OpenTelemetry Metrics Configuration (CONTRACTS.md Section 5.1 & 5.2)
ENABLE_OTEL = os.getenv("ENABLE_OTEL", "true").lower() in ("true", "1", "yes")
OTEL_EXPORTER_OTLP_ENDPOINT = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
ENVIRONMENT = os.getenv("ENVIRONMENT", "demo")

# Dải bucket giây (5ms -> 5s) thay cho mặc định millisecond của OTel SDK
LATENCY_HISTOGRAM_BUCKETS_SECONDS = (
    0.005,
    0.01,
    0.025,
    0.05,
    0.1,
    0.25,
    0.5,
    1.0,
    2.5,
    5.0,
)

predictions_counter = None
latency_histogram = None
prediction_errors_counter = None
prediction_invalid_counter = None

if ENABLE_OTEL:
    try:
        otel_exporter = OTLPMetricExporter(
            endpoint=OTEL_EXPORTER_OTLP_ENDPOINT,
            insecure=True,
        )
        metric_reader = PeriodicExportingMetricReader(
            otel_exporter,
            export_interval_millis=2000,
        )
        meter_provider = MeterProvider(
            resource=Resource.create({"service.name": "pm25-serving"}),
            metric_readers=[metric_reader],
        )
        metrics.set_meter_provider(meter_provider)
        meter = metrics.get_meter("pm25-serving")

        predictions_counter = meter.create_counter(
            "model_predictions_total",
            description="Total number of predictions made",
        )
        latency_histogram = meter.create_histogram(
            "model_prediction_duration_seconds",
            unit="s",
            description="Processing latency for one /predict request in seconds",
            explicit_bucket_boundaries_advisory=LATENCY_HISTOGRAM_BUCKETS_SECONDS,
        )
        prediction_errors_counter = meter.create_counter(
            "model_prediction_errors_total",
            description="Total number of failed /predict requests (HTTP 5xx)",
        )
        prediction_invalid_counter = meter.create_counter(
            "model_prediction_invalid_total",
            description="Total number of predictions failing output sanity bounds (NaN/Inf/<0/>1000)",
        )
    except Exception as ex:
        logger.warning("Không thể khởi tạo OpenTelemetry Metrics: %s", ex)


def prime_metrics(model_name: str, model_version: str) -> None:
    """Khởi tạo counter ở mốc 0 lúc startup để Prometheus increase() không trả 0 ở batch đầu."""
    try:
        if predictions_counter:
            predictions_counter.add(
                0,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                    "station_id": "startup",
                },
            )
        if prediction_errors_counter:
            prediction_errors_counter.add(
                0,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                    "status_code": "500",
                },
            )
        if prediction_invalid_counter:
            prediction_invalid_counter.add(
                0,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                    "station_id": "startup",
                },
            )
    except Exception as ex:
        logger.debug("Không thể khởi tạo mốc 0 cho metric: %s", ex)


def record_prediction_metrics(
    count: int,
    duration_sec: float,
    model_name: str,
    model_version: str,
    station_id: str = "unknown",
) -> None:
    """Ghi nhận metrics thời gian thực theo chuẩn CONTRACTS.md Section 5.1 & 5.2."""
    try:
        if predictions_counter:
            predictions_counter.add(
                count,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                    "station_id": station_id,
                },
            )
        if latency_histogram:
            latency_histogram.record(
                duration_sec,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                },
            )
    except Exception as ex:
        logger.debug("Không thể ghi metric: %s", ex)


def record_prediction_error_metric(
    model_name: str,
    model_version: str,
    status_code: int = 500,
) -> None:
    """Ghi nhận số request /predict thất bại (HTTP 5xx) cho Fast Path SLA."""
    try:
        if prediction_errors_counter:
            prediction_errors_counter.add(
                1,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                    "status_code": str(status_code),
                },
            )
    except Exception as ex:
        logger.debug("Không thể ghi metric lỗi 5xx: %s", ex)


def record_invalid_prediction_metric(
    count: int,
    model_name: str,
    model_version: str,
    station_id: str = "unknown",
) -> None:
    """Ghi nhận số dự đoán vi phạm ngưỡng hợp lệ (NaN/Inf/<0/>1000) trước khi clamp."""
    if count <= 0:
        return
    try:
        if prediction_invalid_counter:
            prediction_invalid_counter.add(
                count,
                {
                    "model_name": model_name,
                    "model_version": model_version,
                    "environment": ENVIRONMENT,
                    "station_id": station_id,
                },
            )
    except Exception as ex:
        logger.debug("Không thể ghi metric invalid output: %s", ex)
