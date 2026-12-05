"""Export one measured MLflow training result for a local monitoring check."""

import math
import time

from mlflow import MlflowClient
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource


def main():
    client = MlflowClient(tracking_uri="http://localhost:5000")
    run = client.get_run("55329658a8f24eb18f7c7622afbc3df9")

    if run.info.status != "FINISHED":
        raise ValueError("Training run has not finished successfully")

    cpu = run.data.metrics.get("train_cpu_seconds")
    if cpu is None or not math.isfinite(cpu) or cpu < 0:
        raise ValueError("Missing or invalid train_cpu_seconds")

    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(
            endpoint="http://localhost:4317",
            insecure=True,
        ),
        export_interval_millis=2000,
    )
    provider = MeterProvider(
        resource=Resource.create({"service.name": "pm25-training-cpu-check"}),
        metric_readers=[reader],
    )
    histogram = provider.get_meter("pm25-training-cpu-check").create_histogram(
        "model_retrain_duration",
        unit="s",
        description="Training process CPU seconds read from MLflow",
    )

    try:
        histogram.record(
            cpu,
            {
                "model_name": "pm25_forecasting",
                "environment": "replay",
                "policy": "manual_train",
            },
        )
        provider.force_flush(timeout_millis=15000)
        print(f"Exported measured training CPU: {cpu} seconds", flush=True)
        print("Keeping exporter alive for Prometheus scraping...", flush=True)
        time.sleep(30)
    finally:
        provider.shutdown(timeout_millis=15000)


if __name__ == "__main__":
    main()
