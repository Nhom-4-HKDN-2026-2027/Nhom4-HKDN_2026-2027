"""Export a measured MLflow training CPU snapshot, not a new training event."""

import argparse
import json
import math
import os
import time

from mlflow import MlflowClient
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource


def training_cpu(run):
    if run.info.status != "FINISHED":
        raise ValueError("Training run has not finished successfully")

    cpu = run.data.metrics.get("train_cpu_seconds")
    if (
        isinstance(cpu, bool)
        or not isinstance(cpu, (int, float))
        or not math.isfinite(cpu)
        or cpu < 0
    ):
        raise ValueError("Missing or invalid train_cpu_seconds")
    return float(cpu)


def validation_mae(run):
    values = {}
    for role, key in (
        ("candidate", "mae"),
        ("persistence", "persistence_mae"),
    ):
        value = run.data.metrics.get(key)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError(f"Missing or invalid {key}")
        values[role] = float(value)
    return values


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument(
        "--policy",
        required=True,
        help="Actual policy associated with this run; do not infer it.",
    )
    parser.add_argument(
        "--tracking-uri",
        default=os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"),
    )
    parser.add_argument(
        "--otlp-endpoint",
        default=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317"),
    )
    parser.add_argument(
        "--environment",
        default=os.getenv("ENVIRONMENT", "replay"),
    )
    parser.add_argument("--hold-seconds", type=float, default=30)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Read and validate MLflow metadata without exporting metrics.",
    )
    parser.add_argument(
        "--include-validation",
        action="store_true",
        help="Also export candidate/Persistence MAE from the same run.",
    )
    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)

    for name in ("run_id", "model_name", "policy", "environment"):
        if not getattr(args, name).strip():
            parser.error(f"--{name.replace('_', '-')} cannot be empty")
    if not math.isfinite(args.hold_seconds) or args.hold_seconds < 0:
        parser.error("--hold-seconds must be finite and nonnegative")

    run = MlflowClient(tracking_uri=args.tracking_uri).get_run(args.run_id)
    declared_model = run.data.tags.get("model_name")
    if declared_model and declared_model != args.model_name:
        raise ValueError("Requested model name differs from the MLflow run tag")
    cpu = training_cpu(run)
    validation = validation_mae(run) if args.include_validation else None
    if validation is not None:
        print("Validation MAE from the same run:", json.dumps(validation), flush=True)

    attributes = {
        "model_name": args.model_name,
        "environment": args.environment,
        "policy": args.policy,
        "source": "mlflow_snapshot",
    }
    print(
        json.dumps(
            {
                "run_id": args.run_id,
                "train_cpu_seconds": cpu,
                "labels": attributes,
                "snapshot_only": True,
            }
        ),
        flush=True,
    )

    if args.dry_run:
        return

    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=args.otlp_endpoint, insecure=True),
        export_interval_millis=2000,
    )
    provider = MeterProvider(
        resource=Resource.create(
            {
                "service.name": "pm25-training-cpu-snapshot",
            }
        ),
        metric_readers=[reader],
    )
    try:
        histogram = provider.get_meter("pm25-training-cpu-snapshot").create_histogram(
            "model_retrain_duration",
            unit="s",
            description="Historical training CPU snapshot read from MLflow",
        )
        if validation is not None:
            gauge = provider.get_meter("pm25-training-cpu-snapshot").create_gauge(
                "model_validation_mae",
                description="Historical validation MAE read from the same MLflow run",
            )
            for role, value in validation.items():
                gauge.set(value, {**attributes, "validation_role": role})

        histogram.record(cpu, attributes)
        if not provider.force_flush(timeout_millis=15000):
            raise RuntimeError("Metric flush did not complete")
        print(
            "Exported historical snapshot; this is not another retraining run.",
            flush=True,
        )
        time.sleep(args.hold_seconds)
    finally:
        provider.shutdown(timeout_millis=15000)


if __name__ == "__main__":
    main()
