"""Export one RC2 scenario as an OTel snapshot without training or database writes."""

import argparse
import csv
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

from retraining.ai_extended_history import validate_extended_history
from retraining.ai_snapshot_metrics import AIReplaySnapshotMetrics


def select_snapshot(source, *, experiment_id, training_window_days, policy, delay_hours):
    validate_extended_history(
        source, experiment_id=experiment_id, training_window_days=training_window_days
    )
    selected = None
    with source.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["policy"] != policy or int(row["delay_hours"]) != delay_hours:
                continue
            timestamp = datetime.fromisoformat(row["sim_time"].replace("Z", "+00:00"))
            if selected is None or timestamp > selected[0]:
                selected = timestamp, row
    if selected is None:
        raise ValueError("Requested policy/delay is unavailable; no zero snapshot exported")
    return selected[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--training-window-days", type=int, choices=(90, 365), required=True)
    parser.add_argument("--delay-hours", type=int, choices=(0, 24, 72), required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--environment", default="replay")
    parser.add_argument(
        "--otlp-endpoint", default=os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "http://localhost:4317")
    )
    parser.add_argument("--hold-seconds", type=float, default=30)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    for key in ("experiment_id", "policy", "model_name", "environment"):
        if not getattr(args, key).strip():
            parser.error(f"Invalid {key}")
    if not math.isfinite(args.hold_seconds) or args.hold_seconds < 0:
        parser.error("hold-seconds must be finite and nonnegative")
    try:
        row = select_snapshot(
            args.input,
            experiment_id=args.experiment_id,
            training_window_days=args.training_window_days,
            policy=args.policy,
            delay_hours=args.delay_hours,
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(
        json.dumps(
            {
                "experiment_id": row["experiment_id"],
                "training_window_days": int(row["training_window_days"]),
                "delay_hours": int(row["delay_hours"]),
                "policy": row["policy"],
                "sim_time": row["sim_time"],
                "training_attempts": int(row["training_attempts"]),
                "drift_events": int(row["drift_events"]),
                "snapshot_only": True,
            }
        ),
        flush=True,
    )
    if args.dry_run:
        print("Dry run: no OTLP, Docker, database or training actions.")
        return

    # Import the SDK only after input validation and the dry-run exit.
    from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
    from opentelemetry.sdk.resources import Resource

    provider = MeterProvider(
        resource=Resource.create({"service.name": "ai-replay-history-snapshot"}),
        metric_readers=[
            PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=args.otlp_endpoint, insecure=True),
                export_interval_millis=2000,
            )
        ],
    )
    try:
        observer = AIReplaySnapshotMetrics(provider.get_meter("ai-replay-monitoring"))
        observer.record_history(row, model_name=args.model_name, environment=args.environment)
        if not provider.force_flush(timeout_millis=15000):
            raise RuntimeError("Snapshot metric flush timed out")
        print(
            "Historical snapshot exported; initial CPU omitted, no live event counters incremented.",
            flush=True,
        )
        time.sleep(args.hold_seconds)
    finally:
        provider.shutdown(timeout_millis=15000)


if __name__ == "__main__":
    main()
