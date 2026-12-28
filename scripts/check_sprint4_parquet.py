"""Replay the repository's Vietnam sample. Never call Serving or export as live."""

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
from scripts.check_sprint4_local import panels, query
from scripts.export_sprint4_live import StationFeed
from scripts.sprint4_vietnam_source import VietnamPartitions


def prepare(root):
    """Construct test captures from a trailing two-hour mean, never using future labels."""
    frame = build_vietnam_features(
        *(
            pd.read_csv(
                Path("data/sample") / f"{name}_hanoi_hcmc.csv", dtype={"station_id": "string"}
            )
            for name in ("openaq_pm25", "openmeteo_weather")
        )
    )
    for date, part in frame.groupby(frame.event_time.dt.strftime("%Y-%m-%d")):
        day = root / f"date={date}"
        day.mkdir()
        part.to_parquet(day / "data.parquet", index=False, compression="snappy")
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


def expected(frame, actual):
    values = {}
    for source in ("openaq", "openmeteo"):
        values["last_ingest_timestamp_seconds", source, None] = frame.event_time.max().timestamp()
    for station, observations in frame.groupby("station_id"):
        times = set(observations.event_time)
        total = sum(t - pd.Timedelta(hours=1) in times for t in times)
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


def check_grafana(reference):
    result = {}
    for panel in panels("s4-vietnam"):
        target = panel["targets"][0]
        expr = target["expr"].replace("$environment", "sample")
        if "vn_" not in expr:
            continue
        metric = expr.split("{")[0].removeprefix("time() - ").removeprefix("vn_")
        frames = query(
            dict(target, expr=expr, instant=True, range=False, intervalMs=5000, maxDataPoints=120)
        )
        for frame in frames:
            labels = frame["schema"]["fields"][-1]["labels"]
            ts, value = (c[-1] for c in frame["data"]["values"])
            if expr.startswith("time()"):
                value = ts / 1000 - value
            result[
                metric, labels.get("source") or labels.get("station_id"), labels.get("series")
            ] = value
    compare(result, reference)
    print(f"Grafana sample: {len(result)} series match the source")


if __name__ == "__main__":
    load_dotenv(Path(".env"))
    with TemporaryDirectory() as temp:
        root = Path(temp)
        ref = check_sample(root)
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
        time.sleep(12)
        check_grafana(ref)
