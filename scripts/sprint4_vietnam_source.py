"""Read Vietnam hourly partitions and captured Serving request/response pairs."""

import logging
import math

import pandas as pd

from ingest.feature_contract import FEATURE_COLUMNS, normalize_feature_table
from scripts.export_workflow_metrics import JsonlTail


def prediction_event(record):
    """Flatten one successful /predict capture, preserving the original baseline."""
    request, response = record.get("request"), record.get("response")
    if not isinstance(request, dict) or not isinstance(response, dict):
        raise ValueError("Expected a request and response")
    features = request.get("features")
    predictions = response.get("predictions")
    if (
        response.get("status") != "success"
        or not isinstance(features, list)
        or len(features) != 1
        or not isinstance(features[0], dict)
        or not isinstance(predictions, list)
        or len(predictions) != 1
    ):
        raise ValueError("Expected one successful station prediction")
    item = features[0]
    return dict(
        kind="prediction",
        station_id=item.get("station_id"),
        event_time=request.get("timestamp") or item.get("event_time"),
        target_time=response.get("target_time"),
        current_pm25=item.get("pm25_ug_m3"),
        prediction=predictions[0],
    )


class VietnamPartitions:
    """Read-only consumer of date=YYYY-MM-DD/data.parquet and optional API captures."""

    def __init__(self, root, feed, captures=None):
        self.root = root
        self.feed = feed
        self.seen = {}
        self.tail = (
            JsonlTail(captures, lambda row: feed.accept(prediction_event(row)))
            if captures
            else None
        )

    def poll(self):
        if self.tail:
            self.tail.poll()
        for path in sorted(self.root.glob("date=*/data.parquet")):
            try:
                stat = path.stat()
                version = (stat.st_ino, stat.st_size, stat.st_mtime_ns)
                if self.seen.get(path) == version:
                    continue
                frame = normalize_feature_table(pd.read_parquet(path))
                if not frame.event_time.dt.strftime("date=%Y-%m-%d").eq(path.parent.name).all():
                    raise ValueError("UTC date mismatch")
                if self.consume(frame):
                    self.seen[path] = version
            except (OSError, ValueError, TypeError) as exc:
                logging.warning("Cannot read %s: %s", path, exc)

    def consume(self, frame):
        complete = True
        for row in frame.itertuples(index=False):
            if row.event_time.timestamp() > self.feed.clock():
                complete = False
                continue
            ts = row.event_time.isoformat()
            if math.isfinite(row.pm25_ug_m3) and row.pm25_ug_m3 >= 0:
                self.feed.accept(dict(kind="ingest", source="openaq", observed_at=ts))
                self.feed.accept(
                    dict(
                        kind="label",
                        station_id=row.station_id,
                        target_time=ts,
                        actual=row.pm25_ug_m3,
                    ),
                    revision=True,
                )
            if (
                all(math.isfinite(getattr(row, col)) for col in FEATURE_COLUMNS[3:])
                and 0 <= row.relative_humidity_pct <= 100
                and row.wind_speed_m_s >= 0
                and 0 <= row.wind_direction_deg <= 360
                and row.precipitation_mm >= 0
            ):
                self.feed.accept(dict(kind="ingest", source="openmeteo", observed_at=ts))
        return complete
