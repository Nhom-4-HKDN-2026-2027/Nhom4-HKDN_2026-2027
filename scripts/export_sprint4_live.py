"""Read normalized Vietnam station events and export paired OTLP gauges."""

import argparse
import logging
import math
import time
from datetime import datetime
from pathlib import Path

from opentelemetry.exporter.otlp.proto.grpc.metric_exporter import OTLPMetricExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import Resource

from ingest.live_vietnam_storage import DEFAULT_OUTPUT_DIR
from scripts.export_workflow_metrics import JsonlTail, RollbackMonitor, WorkflowMonitor
from scripts.sprint4_vietnam_source import VietnamPartitions

SOURCES = ("openaq", "openmeteo")


def timestamp(value):
    dt = datetime.fromisoformat(value)
    if dt.tzinfo is None:
        raise ValueError("Timezone required")
    return dt.timestamp()


def amount(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        or value < 0
    ):
        raise ValueError("Invalid PM2.5")
    return value


class StationFeed:
    """One model stream per process. Keep unmatched hours for late observations."""

    def __init__(self, clock=time.time):
        self.clock = clock
        self.ingest = {}
        self.pairs = {}
        self.forecasts = {}
        self.latest = {}
        self.stats = {}

    def accept(self, row, *, revision=False):
        kind = row.get("kind")
        now = self.clock()
        if kind == "ingest":
            source = row.get("source")
            ts = timestamp(row.get("observed_at"))
            if source not in SOURCES or not 0 < ts <= now:
                raise ValueError("Invalid ingest")
            self.ingest[source] = max(ts, self.ingest.get(source, 0))
            return
        station = row.get("station_id")
        if isinstance(station, str):
            station = station.strip()
        target = timestamp(row.get("target_time"))
        if not isinstance(station, str) or not station.strip() or target % 3600:
            raise ValueError("Expected station and hourly target")
        if kind == "prediction":
            if timestamp(row.get("event_time")) != target - 3600 or target - 3600 > now:
                raise ValueError("Expected one-hour forecast")
            value = (amount(row.get("prediction")), amount(row.get("current_pm25")))
        elif kind == "label" and target <= now:
            value = amount(row.get("actual"))
        else:
            raise ValueError("Invalid kind or future label")
        pair = self.pairs.setdefault((station, target), {})
        if kind in pair:
            if pair[kind] == value:
                return
            if kind != "label" or not revision:
                raise ValueError("Conflicting duplicate")
            # Replaced partitions may correct an observation. Keep the original forecast.
            if "prediction" in pair:
                pred, base = pair["prediction"]
                count, err, ref = self.stats[station]
                self.stats[station] = (
                    count - 1,
                    err - abs(pred - pair[kind]),
                    ref - abs(base - pair[kind]),
                )
        if kind == "prediction":
            self.forecasts[station] = self.forecasts.get(station, 0) + 1
        pair[kind] = value
        if len(pair) == 2:
            pred, base = pair["prediction"]
            actual = pair["label"]
            if station not in self.latest or target >= self.latest[station][0]:
                self.latest[station] = (target, pred, base, actual)
            count, err, ref = self.stats.get(station, (0, 0, 0))
            self.stats[station] = (count + 1, err + abs(pred - actual), ref + abs(base - actual))

    def snapshot(self):
        for source, ts in self.ingest.items():
            yield "last_ingest_timestamp_seconds", ts, {"source": source}
        for station, total in self.forecasts.items():
            labels = {"station_id": station}
            matched = self.stats.get(station, (0, 0, 0))[0]
            yield "pending_hours", total - matched, labels
            yield "label_coverage_ratio", matched / total, labels
        for station, (ts, pred, base, actual) in self.latest.items():
            labels = {"station_id": station}
            count, err, ref = self.stats[station]
            yield "matched_target_seconds", ts, labels
            yield "matched_hours", count, labels
            for series, value in (("model", pred), ("persistence", base), ("label", actual)):
                yield "matched_pm25", value, {**labels, "series": series}
            for series, total in (("model", err), ("persistence", ref)):
                yield "paired_mae", total / count, {**labels, "series": series}


def demo(feed, workflow, audit, now):
    hour = int(now // 3600) * 3600

    def iso(ts):
        return datetime.fromtimestamp(ts).astimezone().isoformat()

    for source in SOURCES:
        feed.accept(dict(kind="ingest", source=source, observed_at=iso(hour)))
    for i in range(3):
        t = hour - (2 - i) * 3600
        key = dict(station_id="DEMO-VN", target_time=iso(t))
        feed.accept(
            dict(
                kind="prediction",
                event_time=iso(t - 3600),
                prediction=20 + i,
                current_pm25=18 + i,
                **key,
            )
        )
        feed.accept(dict(kind="label", actual=21 + i, **key))
    workflow.run(
        dict(
            run_id="demo",
            trigger_type="scheduled",
            requested_at=iso(hour),
            started_at=iso(hour),
            finished_at=iso(hour),
            cpu_seconds=3.5,
            status="rejected",
            promoted=False,
        )
    )
    audit.record(
        dict(
            event="MODEL_ROLLBACK",
            dry_run=False,
            model_name="demo-vn",
            alias="champion",
            timestamp=iso(hour),
            from_version="2",
            to_version="1",
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--feed", type=Path)
    mode.add_argument(
        "--r2", type=Path, metavar="CACHE", help="Sync #93 and capture live forecasts"
    )
    parser.add_argument("--serving-url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--poll-seconds", type=int, default=300)
    mode.add_argument(
        "--partitions",
        type=Path,
        nargs="?",
        const=DEFAULT_OUTPUT_DIR,
        help="Vietnam partition root (default: hourly ingest output directory)",
    )
    parser.add_argument("--captures", type=Path, help="One request/response pair per JSONL line")
    parser.add_argument("--sample", action="store_true", help="Isolate historical partition replay")
    mode.add_argument("--demo", action="store_true")
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--endpoint", default="http://127.0.0.1:14317")
    args = parser.parse_args()
    monitor = None
    if args.r2:
        from dotenv import load_dotenv

        from scripts.sync_sprint4_vietnam import HourlyMonitor

        if args.sample or args.captures or args.poll_seconds < 10:
            parser.error("--r2 uses dedicated live captures and requires --poll-seconds >= 10")
        logging.basicConfig(level=logging.INFO)
        load_dotenv(Path(".env"))
        monitor = HourlyMonitor(args.r2, args.serving_url, args.poll_seconds)
        args.partitions = args.r2
        args.captures = monitor.capture.path
    if (args.sample or args.captures) and not args.partitions:
        parser.error("--sample and --captures require --partitions")
    if args.sample and args.partitions.resolve() == DEFAULT_OUTPUT_DIR.resolve():
        parser.error("Use a separate sample directory outside the live ingest root")
    if args.partitions and not args.partitions.is_dir():
        parser.error("Partition root must be a directory")
    env = "demo" if args.demo else "sample" if args.sample else "live"
    provider = MeterProvider(
        resource=Resource.create({"service.name": "vn-s4-" + env}),
        metric_readers=[
            PeriodicExportingMetricReader(
                OTLPMetricExporter(endpoint=args.endpoint, insecure=True),
                export_interval_millis=5000,
            )
        ],
    )
    meter = provider.get_meter("sprint4-vietnam")
    feed = StationFeed()
    gauges = {}
    try:
        if args.demo:
            workflow = WorkflowMonitor(meter, "demo-vn", "weekly", env)
            demo(feed, workflow, RollbackMonitor(meter, workflow.metrics.attributes), time.time())
        elif args.partitions:
            tail = VietnamPartitions(args.partitions, feed, args.captures)
        else:
            tail = JsonlTail(args.feed, feed.accept)
        while True:
            ok = monitor is None or monitor.tick()
            if not args.demo:
                tail.poll()
            for name, value, labels in feed.snapshot():
                if name not in gauges:
                    gauges[name] = meter.create_gauge("vn_" + name)
                gauges[name].set(value, {"environment": env, **labels})
            if args.once:
                provider.force_flush()
                if not ok:
                    raise SystemExit("R2 or Serving failed. Check the monitoring log.")
                break
            time.sleep(10 if args.partitions else 3)
    except KeyboardInterrupt:
        pass
    finally:
        provider.shutdown()


if __name__ == "__main__":
    main()
