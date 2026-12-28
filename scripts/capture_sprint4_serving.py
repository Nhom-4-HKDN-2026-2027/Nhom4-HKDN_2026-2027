"""Capture current-hour Vietnam forecasts for the Sprint 4 exporter."""

import argparse
import json
import logging
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import pandas as pd

from ingest.feature_contract import FEATURE_COLUMNS, normalize_feature_table
from ingest.live_vietnam_storage import DEFAULT_OUTPUT_DIR, sanitize_physical_bounds
from scripts.export_sprint4_live import amount, timestamp
from scripts.sprint4_vietnam_source import prediction_event

HOUR = pd.Timedelta(hours=1)


def read_window(root, hour):
    parts = []
    for date in ((hour - 24 * HOUR).date(), hour.date()):
        path = root / f"date={date}" / "data.parquet"
        if path.is_file():
            part = normalize_feature_table(pd.read_parquet(path))
            if not part.event_time.dt.date.eq(date).all():
                raise ValueError(f"Wrong UTC partition: {path}")
            parts.append(part)
    if not parts:
        return None
    return sanitize_physical_bounds(pd.concat(parts, ignore_index=True))


def requests_at(frame, hour):
    """Use exact UTC offsets per station and local calendar fields."""
    pm = frame.set_index(["station_id", "event_time"]).pm25_ug_m3
    local = hour.tz_convert("Asia/Ho_Chi_Minh")
    for row in frame.loc[frame.event_time.eq(hour)].itertuples(index=False):
        if pd.isna(row.pm25_ug_m3):
            continue
        features = dict(
            station_id=row.station_id, hour=local.hour, weekday=local.weekday(), month=local.month
        )
        for name in FEATURE_COLUMNS[2:]:
            value = getattr(row, name)
            features[name] = None if pd.isna(value) else float(value)
        for lag in (1, 3, 24):
            value = pm.get((row.station_id, hour - lag * HOUR))
            features[f"pm25_lag_{lag}h"] = None if pd.isna(value) else float(value)
        yield {"timestamp": hour.isoformat(), "features": [features]}


def predict(url, payload):
    request = Request(
        url,
        data=json.dumps(payload, allow_nan=False).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urlopen(request, timeout=10) as response:
        return json.load(response)


def key_for(record):
    event = prediction_event(record)
    base = timestamp(event["event_time"])
    if base % 3600 or timestamp(event["target_time"]) != base + 3600:
        raise ValueError("Wrong forecast horizon")
    amount(event["prediction"])
    amount(event["current_pm25"])
    return event["station_id"], base


class Capture:
    """A single append-only writer per API stream. Preserve the original forecast."""

    def __init__(self, path, url):
        self.path = path
        self.url = url
        self.seen = set()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            with path.open(encoding="utf8") as src:
                for line in src:
                    if not line.endswith("\n"):
                        raise ValueError("Incomplete capture file; check the last line")
                    self.seen.add(key_for(json.loads(line)))

    def run(self, frame, hour, *, replay=False, legacy=False):
        failures = 0
        for payload in requests_at(frame, hour):
            station = payload["features"][0]["station_id"]
            if (station, hour.timestamp()) in self.seen:
                continue
            if not replay and pd.Timestamp.now(tz="UTC").floor("h") != hour:
                break
            if replay and legacy:
                for key in ("hour", "month", "weekday"):
                    payload["features"][0][key] = float(payload["features"][0][key])
            try:
                response = predict(self.url, payload)
                record = dict(request=payload, response=response)
                key = key_for(record)
                line = json.dumps(record, allow_nan=False)
            except (URLError, TimeoutError, ValueError, TypeError, AttributeError) as exc:
                logging.warning("Forecast failed for %s at %s: %s", station, hour, exc)
                failures += 1
                continue
            if not replay and pd.Timestamp.now(tz="UTC") >= hour + HOUR:
                continue
            with self.path.open("a", encoding="utf8") as dst:
                print(line, file=dst)
            self.seen.add(key)
        return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--partitions", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--captures", type=Path, required=True)
    parser.add_argument("--url", default="http://127.0.0.1:8000/predict")
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if not args.partitions.is_dir():
        parser.error("Missing partition directory")
    capture = Capture(args.captures, args.url)
    while True:
        hour = pd.Timestamp.now(tz="UTC").floor("h")
        try:
            frame = read_window(args.partitions, hour)
            if (
                frame is None
                or not frame.loc[frame.event_time.eq(hour), "pm25_ug_m3"].notna().any()
            ):
                raise ValueError("No current-hour PM2.5; waiting for ingest")
            failures = capture.run(frame, hour)
            if failures and args.once:
                raise SystemExit("Failed forecasts; retry with the same capture file")
        except (OSError, ValueError) as exc:
            if args.once:
                raise
            logging.warning("Capture cycle: %s", exc)
        if args.once:
            return
        time.sleep(30)


if __name__ == "__main__":
    main()
