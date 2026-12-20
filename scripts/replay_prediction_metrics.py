"""Replay real API predictions with delayed historical labels."""

import argparse
import heapq
import json
import math
import time
import urllib.request

import pandas as pd
from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource


def request_json(url, payload=None):
    body = None if payload is None else json.dumps(payload, allow_nan=False).encode("utf-8")
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.load(response)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        default="logs/replay-input/replay_dataset.parquet",
    )
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--limit", type=int, default=120)
    parser.add_argument("--label-delay-hours", type=float, default=2)
    parser.add_argument("--pace-seconds", type=float, default=0.5)
    parser.add_argument("--otlp-endpoint", default="http://localhost:4317")
    args = parser.parse_args()

    if args.limit <= 0:
        parser.error("--limit must be positive")
    if not math.isfinite(args.label_delay_hours) or args.label_delay_hours < 0:
        parser.error("--label-delay-hours must be finite and nonnegative")
    if not math.isfinite(args.pace_seconds) or args.pace_seconds < 0:
        parser.error("--pace-seconds must be finite and nonnegative")

    data = pd.read_parquet(args.input)
    required = {"station_id", "event_time", "target_time", "actual"}
    if not required.issubset(data.columns):
        raise ValueError(f"Missing columns: {sorted(required - set(data.columns))}")

    stations = data["station_id"]
    if stations.isna().any() or not stations.map(lambda value: isinstance(value, str)).all():
        raise ValueError("station_id must contain nonempty strings")
    data["station_id"] = stations.str.strip()
    if data["station_id"].eq("").any():
        raise ValueError("station_id cannot be empty")

    for column in ("event_time", "target_time"):
        timestamps = data[column].map(pd.Timestamp)
        if any(pd.isna(t) or t.tzinfo is None for t in timestamps):
            raise ValueError(f"{column} requires a timezone on every timestamp")
        data[column] = pd.to_datetime(timestamps, utc=True)
    if data[["event_time", "target_time"]].isna().any().any():
        raise ValueError("Missing timestamps")
    if not (data["target_time"] - data["event_time"]).eq(pd.Timedelta(hours=1)).all():
        raise ValueError("Forecast horizon must be one hour")
    if data.duplicated(["station_id", "target_time"]).any():
        raise ValueError("Duplicate station/target_time")
    if not data["actual"].map(lambda value: math.isfinite(float(value))).all():
        raise ValueError("Invalid actual labels")

    data = data.sort_values(["event_time", "station_id"]).head(args.limit).reset_index(drop=True)
    if data.empty:
        raise ValueError("Empty replay dataset")

    feature_columns = [column for column in data.columns if column not in required - {"station_id"}]

    base_url = args.api_url.rstrip("/")
    health = request_json(f"{base_url}/health")
    if not health.get("model_loaded"):
        raise RuntimeError("API model is not loaded")
    if health.get("model_version") in (None, "", "unknown"):
        raise RuntimeError("API must report a concrete model version")

    started = time.time_ns()
    print(f"replay_start={started}", flush=True)
    attributes = {
        "replay_start": str(started),
        "model_name": health["model_name"],
        "model_version": str(health["model_version"]),
        "environment": "replay",
        "policy": "no_update",
    }

    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(
            endpoint=args.otlp_endpoint,
            insecure=True,
        ),
        export_interval_millis=2000,
    )
    provider = MeterProvider(
        resource=Resource.create({"service.name": "pm25-label-replay"}),
        metric_readers=[reader],
    )
    meter = provider.get_meter("pm25-label-replay")

    absolute_error = meter.create_histogram(
        "model_prediction_error",
        description="Absolute error for matched real API predictions",
    )
    squared_error = meter.create_histogram(
        "model_prediction_squared_error",
        description="Squared error for matched real API predictions",
    )
    label_delay = meter.create_histogram(
        "model_prediction_label_delay",
        unit="s",
        description="Simulated label arrival minus target_time, in seconds",
    )
    meter.create_gauge("model_replay_start_seconds").set(started / 1e9, attributes)
    created_metric = meter.create_counter("model_predictions_created")
    matched_metric = meter.create_counter("model_prediction_labels_received")
    pending_metric = meter.create_up_down_counter("model_prediction_labels_pending")

    created_metric.add(0, attributes)
    matched_metric.add(0, attributes)
    pending_metric.add(0, attributes)

    pending = []
    created = matched = 0
    error_sum = squared_sum = 0.0
    delay = pd.Timedelta(hours=args.label_delay_hours)

    def receive_labels(now):
        nonlocal matched, error_sum, squared_sum

        while pending and pending[0][0] <= now:
            arrival, _, prediction, actual, target, station_id = heapq.heappop(pending)
            error = prediction - actual

            station_attributes = {**attributes, "station_id": station_id}
            absolute_error.record(abs(error), station_attributes)
            squared_error.record(error * error, station_attributes)
            label_delay.record(
                (arrival - target).total_seconds(),
                station_attributes,
            )
            matched_metric.add(1, attributes)
            pending_metric.add(-1, attributes)

            matched += 1
            error_sum += abs(error)
            squared_sum += error * error

    try:
        for index, row in data.iterrows():
            now = row["event_time"]
            receive_labels(now)

            # Serialize missing feature values as JSON null.
            features = json.loads(data.loc[[index], feature_columns].to_json(orient="records"))
            payload = {
                "timestamp": now.isoformat(),
                "features": features,
            }
            response = request_json(f"{base_url}/predict", payload)

            if (
                response.get("model_name") != attributes["model_name"]
                or str(response.get("model_version")) != attributes["model_version"]
            ):
                raise RuntimeError("Model changed during no_update replay")

            predictions = response["predictions"]
            if len(predictions) != 1:
                raise RuntimeError("Expected one prediction per replay row")

            prediction = float(predictions[0])
            if not math.isfinite(prediction) or not 0 <= prediction <= 1000:
                raise RuntimeError("API returned an invalid prediction")

            created += 1
            created_metric.add(1, attributes)
            pending_metric.add(1, attributes)

            target = row["target_time"]
            heapq.heappush(
                pending,
                (
                    target + delay,
                    created,
                    prediction,
                    float(row["actual"]),
                    target,
                    row["station_id"],
                ),
            )

            assert created == matched + len(pending)

            if created % 12 == 0:
                print(
                    f"created={created} matched={matched} pending={len(pending)} replay_time={now}",
                    flush=True,
                )

            time.sleep(args.pace_seconds)

        print(f"FINAL created={created} matched={matched} pending={len(pending)}")
        if matched:
            print(f"MAE={error_sum / matched:.6f}")
            print(f"RMSE={math.sqrt(squared_sum / matched):.6f}")
        else:
            print("No labels have matured; MAE/RMSE are unavailable.")

        print("Pending labels are retained only until this process exits.")
        print("Label delay uses simulated historical time, not wall-clock time.")
    finally:
        try:
            if not provider.force_flush(timeout_millis=15000):
                raise RuntimeError("OTLP flush timed out")
        finally:
            provider.shutdown(timeout_millis=15000)


if __name__ == "__main__":
    main()
