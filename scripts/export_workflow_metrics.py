"""Export a single model/policy's workflow and Watchdog JSONL history via OTLP."""

import argparse
import json
import logging
import os
import time
from datetime import datetime
from pathlib import Path

from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource

from retraining.metrics import RetrainingMetrics
from retraining.types import RetrainingRunRecord


class WorkflowMonitor:
    """Own one cumulative series per model and policy for the exporter lifetime."""

    def __init__(self, meter, model_name, policy, environment):
        self.metrics = RetrainingMetrics(
            meter, model_name=model_name, policy=policy, environment=environment
        )
        self.drift = meter.create_counter("drift_detected")
        self.drift.add(0, self.metrics.attributes)
        self.seen = set()

    def event(self, event):
        kind = event.get("event_type")
        if kind != "drift_detected" and not (
            kind is None and event.get("schema_version") == "drift_event/1.0"
        ):
            return
        name = self.metrics.attributes["model_name"]
        if event.get("model_name", name) != name:
            raise ValueError("Unexpected model in drift history")
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id.strip():
            raise ValueError("Missing drift event_id")
        if event_id not in self.seen:
            self.drift.add(1, self.metrics.attributes)
            self.seen.add(event_id)

    def run(self, record):
        self.metrics.record(RetrainingRunRecord(**record))


class RollbackMonitor:
    """Count registry transitions from rollback_audit.jsonl, never the Watchdog mirror."""

    def __init__(self, meter, attributes):
        self.attributes = attributes
        self.counter = meter.create_counter(
            "model_rollback", description="Distinct committed registry alias rollbacks"
        )
        self.counter.add(0, attributes)
        self.seen = set()

    def record(self, row):
        if row.get("event") != "MODEL_ROLLBACK" or row.get("dry_run") is not False:
            return
        if row.get("model_name") != self.attributes["model_name"]:
            return
        timestamp = datetime.fromisoformat(row.get("timestamp", ""))
        alias = row.get("alias")
        if timestamp.tzinfo is None or not isinstance(alias, str) or not alias.strip():
            raise ValueError("Rollback requires a timestamp with timezone and an alias")
        versions = tuple(str(row.get(key, "")).strip() for key in ("from_version", "to_version"))
        if not all(v.isdecimal() for v in versions) or versions[0] == versions[1]:
            raise ValueError("Rollback requires two distinct registry versions")
        # The audit schema has no event ID. The same transition can recur at another time.
        key = (timestamp, alias, *versions)
        if key not in self.seen:
            self.counter.add(1, self.attributes)
            self.seen.add(key)


def export_history(meter, model_name, policy, runs, events, rollbacks=None):
    monitor = WorkflowMonitor(meter, model_name, policy, "history")
    if rollbacks is not None:
        audit = RollbackMonitor(meter, monitor.metrics.attributes)
        for row in rollbacks:
            audit.record(row)
    for event in events:
        monitor.event(event)
    for record in runs:
        monitor.run(record)


class JsonlTail:
    """Consume complete JSONL rows only. Reopen on each poll for Windows rotation."""

    def __init__(self, path, consume):
        self.path = path
        self.consume = consume
        self.identity = None
        self.offset = 0

    def poll(self):
        try:
            source = self.path.open("rb")
        except FileNotFoundError:
            return
        with source:
            stat = os.fstat(source.fileno())
            identity = (stat.st_dev, stat.st_ino)
            if self.identity != identity or stat.st_size < self.offset:
                self.identity = identity
                self.offset = 0
            source.seek(self.offset)
            while True:
                line = source.readline()
                if not line.endswith(b"\n"):
                    return
                if line.strip():
                    try:
                        row = json.loads(line)
                        if not isinstance(row, dict):
                            raise ValueError("Expected a JSON object")
                        self.consume(row)
                    except (ValueError, TypeError) as exc:
                        logging.warning(
                            "Skipping invalid row in %s at byte %d: %s", self.path, self.offset, exc
                        )
                self.offset = source.tell()


def rows(path):
    with path.open(encoding="utf-8-sig") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--events", type=Path, required=True)
    parser.add_argument("--rollback-audit", type=Path, help="Registry rollback_audit.jsonl")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--policy", required=True)
    parser.add_argument("--otlp-endpoint", default="http://localhost:4317")
    parser.add_argument(
        "--follow", action="store_true", help="Tail configured logs until interrupted"
    )
    args = parser.parse_args()
    reader = PeriodicExportingMetricReader(
        OTLPMetricExporter(endpoint=args.otlp_endpoint, insecure=True), export_interval_millis=2000
    )
    provider = MeterProvider(
        resource=Resource.create({"service.name": "pm25-workflow-history"}),
        metric_readers=[reader],
    )
    try:
        if args.follow:
            monitor = WorkflowMonitor(
                provider.get_meter("workflow-live"), args.model_name, args.policy, "live"
            )
            tails = [JsonlTail(args.events, monitor.event), JsonlTail(args.runs, monitor.run)]
            if args.rollback_audit:
                audit = RollbackMonitor(
                    provider.get_meter("workflow-live"), monitor.metrics.attributes
                )
                tails.append(JsonlTail(args.rollback_audit, audit.record))
            try:
                while True:
                    for tail in tails:
                        tail.poll()
                    time.sleep(1)
            except KeyboardInterrupt:
                return
        export_history(
            provider.get_meter("workflow-history"),
            args.model_name,
            args.policy,
            rows(args.runs),
            rows(args.events),
            rows(args.rollback_audit) if args.rollback_audit else None,
        )
        if not provider.force_flush(timeout_millis=15000):
            raise RuntimeError("OTLP flush timed out")
    finally:
        provider.shutdown()


if __name__ == "__main__":
    main()
