"""Verify sample partitions offline or with an opt-in local Serving fixture."""

import argparse
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from dotenv import load_dotenv

from ingest.feature_contract import build_vietnam_features
from ingest.live_vietnam_storage import write_idempotent_partitions
from scripts.check_sprint4_local import panels, query
from scripts.export_sprint4_live import StationFeed
from scripts.sprint4_vietnam_source import VietnamPartitions


def write_sample(root):
    """Write Vietnam sample observations using the ingest partition writer."""
    frame = build_vietnam_features(
        *(
            pd.read_csv(
                Path("data/sample") / f"{name}_hanoi_hcmc.csv", dtype={"station_id": "string"}
            )
            for name in ("openaq_pm25", "openmeteo_weather")
        )
    )
    write_idempotent_partitions(frame, root)
    return frame


def prepare(root):
    frame = write_sample(root)
    hour = pd.Timedelta(hours=1)
    pm = frame.set_index(["station_id", "event_time"]).pm25_ug_m3
    with (root / "captures.jsonl").open("w", encoding="utf8") as f:
        for (station, t), current in pm.items():
            previous = pm.get((station, t - hour))
            if previous is None:
                continue
            record = {
                "request": {
                    "timestamp": t.isoformat(),
                    "features": [{"station_id": station, "pm25_ug_m3": current}],
                },
                "response": {
                    "status": "success",
                    "target_time": (t + hour).isoformat(),
                    "predictions": [(current + previous) / 2],
                },
            }
            print(json.dumps(record, allow_nan=False), file=f)
    # Independent reference: exact UTC offsets, not row offsets across missing hours.
    actual = pm.rename("label").reset_index()
    for hours, col in [(1, "persistence"), (2, "previous")]:
        lag = pm.rename(col).reset_index()
        lag.event_time += hour * hours
        actual = actual.merge(lag, on=["station_id", "event_time"], validate="one_to_one")
    actual["model"] = (actual.previous + actual.persistence) / 2
    return frame, actual


def expected(frame, actual, totals=None):
    values = {}
    for source in ("openaq", "openmeteo"):
        values["last_ingest_timestamp_seconds", source, None] = frame.event_time.max().timestamp()
    for station, observations in frame.groupby("station_id"):
        times = set(observations.event_time)
        total = sum(t - pd.Timedelta(hours=1) in times for t in times)
        if totals is not None:
            total = totals.get(station, 0)
        if total:
            matched = int((actual.station_id == station).sum())
            values["pending_hours", station, None] = total - matched
            values["label_coverage_ratio", station, None] = matched / total
    for station, group in actual.groupby("station_id"):
        last = group.sort_values("event_time").iloc[-1]
        values["matched_target_seconds", station, None] = last.event_time.timestamp()
        values["matched_hours", station, None] = len(group)
        for series in ("model", "persistence", "label"):
            values["matched_pm25", station, series] = last[series]
            if series != "label":
                values["paired_mae", station, series] = (group[series] - group.label).abs().mean()
    return values


def compare(result, reference):
    if set(result) != set(reference):
        raise ValueError(f"Unexpected series: {set(result) ^ set(reference)}")
    for k, value in reference.items():
        if not math.isclose(result[k], value, abs_tol=1e-8):
            raise ValueError(f"{k}: {result[k]} != {value}")


def check_sample(root):
    frame, actual = prepare(root)
    feed = StationFeed()
    source = VietnamPartitions(root, feed, root / "captures.jsonl")
    source.poll()
    source.poll()
    reference = expected(frame, actual)
    compare(
        {
            (n, labels.get("source") or labels.get("station_id"), labels.get("series")): v
            for n, v, labels in feed.snapshot()
        },
        reference,
    )
    print(
        f"{len(frame)} observations, {len(actual)} matched station-hours, {actual.station_id.nunique()} stations"
    )
    return reference


class SampleMismatch(ValueError):
    """The collector may still expose the previous sample."""


def check_grafana(reference):
    """Check aggregate and station-level Grafana queries against paired observations."""
    targets = {p["id"]: p["targets"][0] for p in panels("s4-vietnam")}
    stations = sorted(st for metric, st, _ in reference if metric == "pending_hours")
    result, expected_values = {}, {}
    for selected in [".*", *stations]:
        group = stations if selected == ".*" else [selected]
        counts = {st: reference.get(("matched_hours", st, None), 0) for st in group}
        matched = sum(counts.values())
        pending = sum(reference["pending_hours", st, None] for st in group)
        expected_values[selected, 8, None] = matched
        expected_values[selected, 10, None] = pending
        expected_values[selected, 9, None] = matched / (matched + pending)
        if matched:
            for series in ("label", "model", "persistence"):
                points = [reference["matched_pm25", st, series] for st, n in counts.items() if n]
                expected_values[selected, 3, series] = sum(points) / len(points)
                if series != "label":
                    expected_values[selected, 4, series] = (
                        sum(
                            reference["paired_mae", st, series] * n for st, n in counts.items() if n
                        )
                        / matched
                    )
        if selected == ".*":
            times = {
                st: v
                for (metric, st, _), v in reference.items()
                if metric == "last_ingest_timestamp_seconds"
            }
            expected_values[selected, 2, None] = min(times.values())
            for source, ts in times.items():
                expected_values[selected, 1, source] = ts
        for panel in (1, 2, 3, 4, 8, 9, 10):
            if (panel in (1, 2) and selected != ".*") or (panel in (3, 4) and not matched):
                continue
            target = targets[panel]
            expr = (
                target["expr"]
                .replace("$environment", "sample")
                .replace("${station:regex}", selected)
            )
            frames = query(
                dict(
                    target, expr=expr, instant=True, range=False, intervalMs=5000, maxDataPoints=120
                )
            )
            for frame in frames:
                labels = frame["schema"]["fields"][-1].get("labels", {})
                ts, value = (c[-1] for c in frame["data"]["values"])
                if panel in (1, 2):
                    value = ts / 1000 - value
                result[selected, panel, labels.get("source") or labels.get("series")] = value
    try:
        compare(result, expected_values)
    except ValueError as exc:
        raise SampleMismatch(str(exc)) from exc
    print(f"Grafana sample: {len(result)} values match across All and {len(stations)} stations")


def check_serving(root, port, legacy=False):
    from scripts.capture_sprint4_serving import Capture, read_window

    frame = write_sample(root)
    path = root / "captures.jsonl"
    client = Capture(path, f"http://127.0.0.1:{port}/predict")
    issued = frame.sort_values("event_time").groupby("station_id").tail(6)
    for hour, subset in issued.groupby("event_time"):
        batch = read_window(root, hour)
        batch = batch.loc[batch.station_id.isin(subset.station_id)]
        if client.run(batch, hour, replay=True, legacy=legacy):
            raise RuntimeError("Sample Serving failed")
    records = [json.loads(line) for line in path.read_text(encoding="utf8").splitlines()]
    forecasts = pd.DataFrame(
        [
            (
                r["request"]["features"][0]["station_id"],
                pd.Timestamp(r["request"]["timestamp"]),
                r["response"]["predictions"][0],
            )
            for r in records
        ],
        columns=["station_id", "event_time", "model"],
    )
    keys = ["station_id", "event_time"]
    issued = issued[keys + ["pm25_ug_m3"]]
    joined = issued.merge(forecasts, on=keys, validate="one_to_one")
    if len(joined) != len(issued) or len(joined) != len(records):
        raise ValueError("Missing or extra station-hour forecasts")
    joined["event_time"] += pd.Timedelta(hours=1)
    actual = joined.rename(columns={"pm25_ug_m3": "persistence"}).merge(
        frame[keys + ["pm25_ug_m3"]].rename(columns={"pm25_ug_m3": "label"}),
        on=keys,
        validate="one_to_one",
    )
    print(
        f"Sample HTTP: {len(joined)} predictions, {len(actual)} matched, {len(joined) - len(actual)} pending"
    )
    return expected(frame, actual, forecasts.groupby("station_id").size())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serving-port", type=int)
    parser.add_argument("--legacy-calendar", action="store_true")
    args = parser.parse_args()
    load_dotenv(Path(".env"))
    with TemporaryDirectory() as temp:
        root = Path(temp)
        ref = (
            check_serving(root, args.serving_port, args.legacy_calendar)
            if args.serving_port
            else check_sample(root)
        )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.export_sprint4_live",
                "--sample",
                "--partitions",
                temp,
                "--captures",
                str(root / "captures.jsonl"),
                "--once",
            ],
            check=True,
        )
        # Let Prometheus scrape the new gauges before comparing with a prior sample.
        deadline = time.monotonic() + 45
        while True:
            time.sleep(3)
            try:
                check_grafana(ref)
                break
            except SampleMismatch:
                if time.monotonic() >= deadline:
                    raise
