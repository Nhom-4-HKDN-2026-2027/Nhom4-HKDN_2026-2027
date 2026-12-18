"""Hourly replay and delayed-label simulator for Beijing Multi-Site and Vietnam data.

Reads normalized 8-column observations via ``ingest.sources.load_observations()`` (from
``ingest/sources.toml``: ``beijing`` on MinIO ``s3://raw/beijing_pm25/``, ``vietnam_sample``,
``vietnam``, or a local Parquet/CSV path) and releases them hour by hour together with
delayed actual PM2.5 labels (configurable delay: 0h, 24h, 72h, ...).

Delay & Fair-Scoring Rules:
- A 1-hour-ahead forecast issued at ``event_time`` targets ``target_time = event_time + 1h``.
- ``delay_hours`` applies to the ground-truth label stream (``delayed_labels``):
  ``label_available_at = target_time + delay_hours``.
- Labels arriving at or after ``end_utc`` (``label_available_at >= end_utc``) are NOT emitted
  to ``delayed_labels.parquet``; only their count is recorded under ``total_pending_labels``
  in ``replay_manifest.json``.
- When comparing policies across ``0h``, ``24h``, and ``72h`` delays over ``[start_utc, end_utc)``,
  all three runs MUST evaluate only forecasts whose ``target_time < end_utc - 72h`` (via
  ``compute_common_target_cutoff(end_utc, 72)`` / ``target_end_utc`` in
  ``join_predictions_with_available_labels``) so every delay tier is scored on the exact same
  set of matured ground-truth labels.
"""

from __future__ import annotations

import argparse
import json
import logging
import time
import tomllib
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from ingest.feature_contract import (
    FEATURE_COLUMNS,
    build_vietnam_features,
    normalize_feature_table,
)
from ingest.minio_storage import create_client, ensure_buckets
from ingest.pipeline_config import PROJECT_ROOT
from ingest.sources import load_observations

logger = logging.getLogger(__name__)

DEFAULT_START_UTC = "2016-01-01T00:00:00Z"
DEFAULT_END_UTC = "2016-04-01T00:00:00Z"
DEFAULT_DELAY_HOURS = 24
DEFAULT_FORECAST_HORIZON_HOURS = 1
DEFAULT_MAX_COMPARISON_DELAY_HOURS = 72
DEFAULT_SOURCES_CONFIG = PROJECT_ROOT / "ingest" / "sources.toml"
DEFAULT_WINDOW_CONFIG = PROJECT_ROOT / "ingest" / "replay_windows_2016.toml"
DEFAULT_STAGING_BUCKET = "staging"

LABEL_COLUMNS = [
    "station_id",
    "target_time",
    "actual_pm25_ug_m3",
    "label_available_at",
    "delay_hours",
]


@dataclass(frozen=True)
class ReplayStep:
    """One simulated hour emitted by the replay engine."""

    sim_time: pd.Timestamp
    hourly_batch: pd.DataFrame
    released_labels: pd.DataFrame


@dataclass(frozen=True)
class ReplaySummary:
    """Summary metadata written to ``replay_manifest.json`` after a replay run."""

    source_type: str
    start_utc: str
    end_utc: str
    common_eval_target_cutoff_utc: str
    delay_hours: int
    forecast_horizon_hours: int
    speed_hours_per_sec: float
    total_hours_simulated: int
    total_batch_rows: int
    total_released_labels: int
    total_valid_released_labels: int
    total_missing_released_labels: int
    total_pending_labels: int
    stations: list[str]
    batch_columns: list[str]
    label_columns: list[str]
    output_dir: str
    hourly_batches_file: str
    delayed_labels_file: str
    created_at_utc: str


@dataclass(frozen=True)
class ReplayWindowSpec:
    """Preconfigured evaluation window loaded from ``replay_windows_2016.toml``."""

    name: str
    description: str
    source: str
    start_utc: str
    end_utc: str
    common_eval_target_cutoff_utc: str
    horizon_hours: int
    max_comparison_delay_hours: int
    delays_hours: tuple[int, ...]
    output_dir_template: str
    minio_prefix_template: str

    def output_dir_for_delay(self, delay_hours: int) -> Path:
        return Path(self.output_dir_template.format(window=self.name, delay=delay_hours))

    def minio_prefix_for_delay(self, delay_hours: int) -> str:
        return self.minio_prefix_template.format(window=self.name, delay=delay_hours)


def _parse_utc_timestamp(
    value: str | pd.Timestamp, *, require_whole_hour: bool = True
) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if pd.isna(ts) or ts.tzinfo is None:
        raise ValueError(f"Timestamp must be timezone-aware ISO 8601 UTC: {value!r}")
    ts = ts.tz_convert("UTC")
    if require_whole_hour and ts != ts.floor("h"):
        raise ValueError(f"Timestamp must align to whole hours: {value!r}")
    return ts


def _validate_replay_params(
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    delay_hours: int,
    forecast_horizon_hours: int,
    speed: float,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    start = _parse_utc_timestamp(start_utc)
    end = _parse_utc_timestamp(end_utc)
    if end <= start:
        raise ValueError("end_utc must be strictly greater than start_utc")
    if delay_hours < 0:
        raise ValueError("delay_hours must be >= 0")
    if forecast_horizon_hours < 1:
        raise ValueError("forecast_horizon_hours must be >= 1")
    if speed < 0:
        raise ValueError("speed must be >= 0 (0 disables sleeping)")
    return start, end


def compute_common_target_cutoff(
    end_utc: str | pd.Timestamp,
    max_delay_hours: int = DEFAULT_MAX_COMPARISON_DELAY_HOURS,
) -> pd.Timestamp:
    """Return ``end_utc - max_delay_hours`` for fair cross-delay forecast scoring.

    For example, with ``max_delay_hours=72``, evaluating only forecasts whose
    ``target_time < end_utc - 72h`` ensures ``0h``, ``24h``, and ``72h`` replay runs
    are scored on the exact same set of matured ground-truth labels.
    """
    if max_delay_hours < 0:
        raise ValueError("max_delay_hours must be >= 0")
    end = _parse_utc_timestamp(end_utc)
    return end - pd.Timedelta(hours=max_delay_hours)


def load_replay_window_configs(
    config_path: Path = DEFAULT_WINDOW_CONFIG,
) -> dict[str, ReplayWindowSpec]:
    """Load and validate preconfigured evaluation windows from a TOML file."""
    resolved = Path(config_path)
    with resolved.open("rb") as handle:
        payload = tomllib.load(handle)

    defaults = payload.get("defaults") or {}
    if not isinstance(defaults, Mapping):
        raise ValueError("[defaults] in replay window config must be a TOML table")
    raw_windows = payload.get("windows")
    if not isinstance(raw_windows, Mapping) or not raw_windows:
        raise ValueError("Replay window config must define a non-empty [windows] table")

    specs: dict[str, ReplayWindowSpec] = {}
    for raw_name, raw_cfg in raw_windows.items():
        if not isinstance(raw_cfg, Mapping):
            raise ValueError(f"[windows.{raw_name}] must be a TOML table")
        name = str(raw_name).strip().lower()
        if not name or name == "all":
            raise ValueError(f"Invalid replay window name: {raw_name!r}")
        if name in specs:
            raise ValueError(f"Duplicate replay window name (case-insensitive): {raw_name!r}")

        merged: dict[str, Any] = {**defaults, **raw_cfg}
        if "start_utc" not in merged or "end_utc" not in merged:
            raise ValueError(f"[windows.{name}] must specify start_utc and end_utc")

        source = str(merged.get("source", "beijing")).strip()
        if not source:
            raise ValueError(f"[windows.{name}] source must be a non-empty string")
        description = str(merged.get("description", "")).strip()
        start_ts = _parse_utc_timestamp(str(merged["start_utc"]))
        end_ts = _parse_utc_timestamp(str(merged["end_utc"]))
        start_utc = start_ts.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_utc = end_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

        horizon_hours = int(merged.get("horizon_hours", DEFAULT_FORECAST_HORIZON_HOURS))
        max_cmp = int(merged.get("max_comparison_delay_hours", DEFAULT_MAX_COMPARISON_DELAY_HOURS))
        raw_delays = merged.get("delays_hours", [0, 24, 72])
        if (
            not isinstance(raw_delays, Sequence)
            or isinstance(raw_delays, (str, bytes))
            or not raw_delays
        ):
            raise ValueError(f"[windows.{name}] delays_hours must be a non-empty list of integers")
        delays_hours = tuple(int(d) for d in raw_delays)
        for delay in delays_hours:
            _validate_replay_params(start_utc, end_utc, delay, horizon_hours, 0.0)

        expected_cutoff_ts = compute_common_target_cutoff(end_utc, max_cmp)
        if "common_eval_target_cutoff_utc" in merged:
            configured_cutoff_ts = _parse_utc_timestamp(
                str(merged["common_eval_target_cutoff_utc"])
            )
            if configured_cutoff_ts != expected_cutoff_ts:
                raise ValueError(
                    f"[windows.{name}] common_eval_target_cutoff_utc "
                    f"({configured_cutoff_ts.strftime('%Y-%m-%dT%H:%M:%SZ')}) does not match "
                    f"end_utc - {max_cmp}h ({expected_cutoff_ts.strftime('%Y-%m-%dT%H:%M:%SZ')})"
                )
        cutoff_utc = expected_cutoff_ts.strftime("%Y-%m-%dT%H:%M:%SZ")

        output_tpl = str(
            merged.get("output_dir_template", "data/raw/replay/beijing_2016_{window}_delay{delay}h")
        )
        minio_tpl = str(
            merged.get("minio_prefix_template", "replay/beijing_2016_{window}_delay{delay}h")
        )
        try:
            output_tpl.format(window=name, delay=delays_hours[0])
            minio_tpl.format(window=name, delay=delays_hours[0])
        except KeyError as exc:
            raise ValueError(
                f"[windows.{name}] template contains unsupported placeholder {exc} "
                "(only {window} and {delay} are supported)"
            ) from exc

        specs[name] = ReplayWindowSpec(
            name=name,
            description=description,
            source=source,
            start_utc=start_utc,
            end_utc=end_utc,
            common_eval_target_cutoff_utc=cutoff_utc,
            horizon_hours=horizon_hours,
            max_comparison_delay_hours=max_cmp,
            delays_hours=delays_hours,
            output_dir_template=output_tpl,
            minio_prefix_template=minio_tpl,
        )
    return specs


def expand_replay_window_runs(
    config_path: Path = DEFAULT_WINDOW_CONFIG,
    *,
    window: str = "all",
    delays: Sequence[int] | None = None,
) -> list[tuple[ReplayWindowSpec, int]]:
    """Expand ``window`` ('q1'..'q4' or 'all') and ``delays`` into ``(spec, delay_hours)`` pairs."""
    specs = load_replay_window_configs(config_path)
    key = window.strip().lower()
    if key == "all":
        selected = list(specs.values())
    elif key in specs:
        selected = [specs[key]]
    else:
        available = ", ".join([*specs.keys(), "all"])
        raise ValueError(f"Unknown replay window {window!r}; choose from: {available}")

    explicit_delays: tuple[int, ...] | None = None
    if delays is not None:
        explicit_delays = tuple(int(d) for d in delays)
        if not explicit_delays or any(d < 0 for d in explicit_delays):
            raise ValueError("delays must be a non-empty sequence of non-negative integers")

    runs: list[tuple[ReplayWindowSpec, int]] = []
    for spec in selected:
        for delay in explicit_delays if explicit_delays is not None else spec.delays_hours:
            runs.append((spec, delay))
    return runs


def _atomic_write_parquet(frame: pd.DataFrame, target_path: Path) -> None:
    """Write Parquet atomically via a temporary sibling file for safe live polling."""
    tmp_path = target_path.with_suffix(target_path.suffix + ".tmp")
    frame.to_parquet(tmp_path, index=False, compression="snappy")
    tmp_path.replace(target_path)


def _read_parquet_source(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read either a single Parquet file or all ``hour=*.parquet`` files in a directory."""
    resolved = Path(path)
    if resolved.is_file():
        return pd.read_parquet(resolved)
    if resolved.is_dir():
        hour_files = sorted(resolved.glob("hour=*.parquet"))
        if not hour_files:
            return pd.DataFrame(columns=columns)
        return pd.concat([pd.read_parquet(f) for f in hour_files], ignore_index=True)
    raise FileNotFoundError(f"Replay Parquet path does not exist: {resolved}")


def _filter_window(
    frame: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    forecast_horizon_hours: int,
) -> pd.DataFrame:
    """Keep observations needed for the replay window plus trailing target horizon."""
    normalized = normalize_feature_table(frame)
    upper_bound = end + pd.Timedelta(hours=forecast_horizon_hours)
    subset = normalized[
        (normalized["event_time"] >= start) & (normalized["event_time"] < upper_bound)
    ]
    return subset.sort_values(["event_time", "station_id"]).reset_index(drop=True)


def load_source_for_replay(
    source: str,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    *,
    sources_config: Path = DEFAULT_SOURCES_CONFIG,
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Load admitted 8-column observations for ``[start_utc, end_utc + horizon)`` via ``load_observations``."""
    start, end = _validate_replay_params(
        start_utc, end_utc, delay_hours=0, forecast_horizon_hours=forecast_horizon_hours, speed=0.0
    )
    upper_bound = end + pd.Timedelta(hours=forecast_horizon_hours)
    admitted = load_observations(
        source,
        Path(sources_config),
        start_utc=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        end_utc=upper_bound.strftime("%Y-%m-%dT%H:%M:%SZ"),
    )
    return admitted.sort_values(["event_time", "station_id"]).reset_index(drop=True)


def load_beijing_from_minio(
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    *,
    sources_config: Path = DEFAULT_SOURCES_CONFIG,
    source_name: str = "beijing",
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Load Beijing observations from MinIO via ``ingest.sources.load_observations``."""
    return load_source_for_replay(
        source_name,
        start_utc,
        end_utc,
        sources_config=sources_config,
        forecast_horizon_hours=forecast_horizon_hours,
    )


def load_from_local_parquet(
    directory: Path,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    *,
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Load 8-column Parquet partitions (or a single Parquet/CSV file) from local disk."""
    path = Path(directory)
    start = _parse_utc_timestamp(start_utc)
    end = _parse_utc_timestamp(end_utc)
    if path.is_file():
        if path.suffix.lower() == ".csv":
            frame = pd.read_csv(path, dtype={"station_id": "string"})
        else:
            frame = pd.read_parquet(path, columns=FEATURE_COLUMNS)
        return _filter_window(frame, start, end, forecast_horizon_hours)

    upper_bound = end + pd.Timedelta(hours=forecast_horizon_hours)
    needed_years = set(range(start.year, upper_bound.year + 1))
    parquet_files = sorted(path.rglob("*.parquet"))
    selected: list[Path] = []
    for file_path in parquet_files:
        year_part = next((p for p in file_path.parts if p.startswith("year=")), None)
        if year_part is None or int(year_part.split("=", 1)[1]) in needed_years:
            selected.append(file_path)
    if not selected:
        raise FileNotFoundError(f"No Parquet files found under {path}")
    frames = [pd.read_parquet(file_path, columns=FEATURE_COLUMNS) for file_path in selected]
    return _filter_window(pd.concat(frames, ignore_index=True), start, end, forecast_horizon_hours)


def load_vietnam_csvs(
    pm25_csv: Path,
    weather_csv: Path,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    *,
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Load custom Vietnam OpenAQ + Open-Meteo CSVs via the shared 8-column contract adapter."""
    start = _parse_utc_timestamp(start_utc)
    end = _parse_utc_timestamp(end_utc)
    pm25 = pd.read_csv(pm25_csv, dtype={"station_id": "string"})
    weather = pd.read_csv(weather_csv, dtype={"station_id": "string"})
    joined = build_vietnam_features(pm25, weather)
    return _filter_window(joined, start, end, forecast_horizon_hours)


def build_delayed_label_schedule(
    observations: pd.DataFrame,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    *,
    delay_hours: int = DEFAULT_DELAY_HOURS,
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
) -> pd.DataFrame:
    """Build the full delayed-label schedule for forecasts made in ``[start_utc, end_utc)``.

    For each forecast issued at ``event_time`` (with target ``target_time = event_time +
    forecast_horizon_hours``), the true ``pm25_ug_m3`` observed at ``target_time`` becomes
    available only at ``label_available_at = target_time + delay_hours``.
    Missing actual PM2.5 values remain ``NaN`` in the raw schedule and are never imputed;
    scoring consumers filter them out via ``read_available_labels(..., drop_missing=True)``.
    """
    start, end = _validate_replay_params(
        start_utc, end_utc, delay_hours, forecast_horizon_hours, speed=0.0
    )
    normalized = normalize_feature_table(observations)
    horizon = pd.Timedelta(hours=forecast_horizon_hours)
    delay = pd.Timedelta(hours=delay_hours)

    target_start = start + horizon
    target_end = end + horizon
    targets = normalized[
        (normalized["event_time"] >= target_start) & (normalized["event_time"] < target_end)
    ][["station_id", "event_time", "pm25_ug_m3"]].copy()

    if targets.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)

    targets = targets.rename(
        columns={"event_time": "target_time", "pm25_ug_m3": "actual_pm25_ug_m3"}
    )
    targets["label_available_at"] = targets["target_time"] + delay
    targets["delay_hours"] = int(delay_hours)
    targets = targets[LABEL_COLUMNS].sort_values(
        ["label_available_at", "target_time", "station_id"]
    )
    return targets.reset_index(drop=True)


def iter_hourly_replay(
    observations: pd.DataFrame,
    start_utc: str | pd.Timestamp,
    end_utc: str | pd.Timestamp,
    *,
    delay_hours: int = DEFAULT_DELAY_HOURS,
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
    speed: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Iterator[ReplayStep]:
    """Yield one ``ReplayStep`` per simulated UTC hour in ``[start_utc, end_utc)``.

    At each simulated clock tick ``sim_time``:
    - ``hourly_batch`` contains the 8-column observations whose ``event_time == sim_time``.
    - ``released_labels`` contains the actual labels whose ``label_available_at == sim_time``
      (labels with ``label_available_at >= end_utc`` are never released).
    """
    start, end = _validate_replay_params(
        start_utc, end_utc, delay_hours, forecast_horizon_hours, speed
    )
    normalized = normalize_feature_table(observations)
    window_obs = normalized[
        (normalized["event_time"] >= start) & (normalized["event_time"] < end)
    ].copy()
    label_schedule = build_delayed_label_schedule(
        normalized,
        start,
        end,
        delay_hours=delay_hours,
        forecast_horizon_hours=forecast_horizon_hours,
    )

    obs_by_hour = {
        ts: grp.sort_values("station_id").reset_index(drop=True)
        for ts, grp in window_obs.groupby("event_time", sort=True)
    }
    labels_by_release = (
        {
            ts: grp.sort_values(["target_time", "station_id"]).reset_index(drop=True)
            for ts, grp in label_schedule.groupby("label_available_at", sort=True)
        }
        if not label_schedule.empty
        else {}
    )

    empty_batch = pd.DataFrame(columns=FEATURE_COLUMNS)
    empty_labels = pd.DataFrame(columns=LABEL_COLUMNS)
    hours = pd.date_range(start, end, freq="h", inclusive="left", tz="UTC")
    sleep_seconds = (1.0 / speed) if speed > 0 else 0.0

    for idx, sim_time in enumerate(hours):
        if idx > 0 and sleep_seconds > 0:
            sleep_fn(sleep_seconds)
        batch = obs_by_hour.get(sim_time, empty_batch.copy())
        released = labels_by_release.get(sim_time, empty_labels.copy())
        yield ReplayStep(sim_time=sim_time, hourly_batch=batch, released_labels=released)


def run_replay(
    observations: pd.DataFrame,
    output_dir: Path,
    start_utc: str | pd.Timestamp = DEFAULT_START_UTC,
    end_utc: str | pd.Timestamp = DEFAULT_END_UTC,
    *,
    source_type: str = "beijing",
    delay_hours: int = DEFAULT_DELAY_HOURS,
    forecast_horizon_hours: int = DEFAULT_FORECAST_HORIZON_HOURS,
    max_comparison_delay_hours: int = DEFAULT_MAX_COMPARISON_DELAY_HOURS,
    speed: float = 0.0,
    write_per_hour_files: bool = False,
    upload_minio: bool = False,
    staging_bucket: str = DEFAULT_STAGING_BUCKET,
    minio_prefix: str = "replay/beijing_2016",
    client=None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> ReplaySummary:
    """Execute the hourly replay, write feature-ready Parquet outputs, and record a manifest."""
    start, end = _validate_replay_params(
        start_utc, end_utc, delay_hours, forecast_horizon_hours, speed
    )
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    batches_dir = out / "hourly_batches"
    labels_dir = out / "delayed_labels"
    if write_per_hour_files:
        batches_dir.mkdir(parents=True, exist_ok=True)
        labels_dir.mkdir(parents=True, exist_ok=True)

    full_schedule = build_delayed_label_schedule(
        observations,
        start,
        end,
        delay_hours=delay_hours,
        forecast_horizon_hours=forecast_horizon_hours,
    )

    batch_frames: list[pd.DataFrame] = []
    label_frames: list[pd.DataFrame] = []
    hours_simulated = 0

    for step in iter_hourly_replay(
        observations,
        start,
        end,
        delay_hours=delay_hours,
        forecast_horizon_hours=forecast_horizon_hours,
        speed=speed,
        sleep_fn=sleep_fn,
    ):
        hours_simulated += 1
        tag = step.sim_time.strftime("%Y%m%dT%H00Z")
        if not step.hourly_batch.empty:
            batch_frames.append(step.hourly_batch)
            if write_per_hour_files:
                _atomic_write_parquet(step.hourly_batch, batches_dir / f"hour={tag}.parquet")
        if not step.released_labels.empty:
            label_frames.append(step.released_labels)
            if write_per_hour_files:
                _atomic_write_parquet(step.released_labels, labels_dir / f"hour={tag}.parquet")

    all_batches = (
        pd.concat(batch_frames, ignore_index=True)
        if batch_frames
        else pd.DataFrame(columns=FEATURE_COLUMNS)
    )
    all_labels = (
        pd.concat(label_frames, ignore_index=True)
        if label_frames
        else pd.DataFrame(columns=LABEL_COLUMNS)
    )

    batches_path = out / "hourly_batches.parquet"
    labels_path = out / "delayed_labels.parquet"
    _atomic_write_parquet(all_batches, batches_path)
    _atomic_write_parquet(all_labels, labels_path)

    valid_released = (
        int(all_labels["actual_pm25_ug_m3"].notna().sum()) if not all_labels.empty else 0
    )
    missing_released = len(all_labels) - valid_released
    common_cutoff = compute_common_target_cutoff(end, max_comparison_delay_hours)

    stations = (
        sorted(all_batches["station_id"].astype(str).unique().tolist())
        if not all_batches.empty
        else []
    )
    summary = ReplaySummary(
        source_type=source_type,
        start_utc=start.strftime("%Y-%m-%dT%H:%M:%SZ"),
        end_utc=end.strftime("%Y-%m-%dT%H:%M:%SZ"),
        common_eval_target_cutoff_utc=common_cutoff.strftime("%Y-%m-%dT%H:%M:%SZ"),
        delay_hours=int(delay_hours),
        forecast_horizon_hours=int(forecast_horizon_hours),
        speed_hours_per_sec=float(speed),
        total_hours_simulated=hours_simulated,
        total_batch_rows=len(all_batches),
        total_released_labels=len(all_labels),
        total_valid_released_labels=valid_released,
        total_missing_released_labels=missing_released,
        total_pending_labels=max(0, len(full_schedule) - len(all_labels)),
        stations=stations,
        batch_columns=FEATURE_COLUMNS,
        label_columns=LABEL_COLUMNS,
        output_dir=str(out),
        hourly_batches_file=str(batches_path),
        delayed_labels_file=str(labels_path),
        created_at_utc=datetime.now(UTC).isoformat(),
    )
    manifest_path = out / "replay_manifest.json"
    manifest_path.write_text(json.dumps(asdict(summary), indent=2) + "\n", encoding="utf-8")

    if upload_minio:
        s3 = client or create_client()
        ensure_buckets(s3, buckets=(staging_bucket,))
        prefix = minio_prefix.strip("/")
        for local_file in (batches_path, labels_path, manifest_path):
            s3.upload_file(str(local_file), staging_bucket, f"{prefix}/{local_file.name}")

    return summary


def read_available_batches(
    batches_path: Path,
    as_of_utc: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Read 8-column observation batches emitted up to ``as_of_utc`` (file or hourly dir).

    Ensures downstream feature computation at forecast time ``as_of_utc`` only sees
    observations with ``event_time <= as_of_utc``.
    """
    frame = _read_parquet_source(batches_path, FEATURE_COLUMNS)
    if frame.empty:
        return pd.DataFrame(columns=FEATURE_COLUMNS)
    normalized = normalize_feature_table(frame)
    if as_of_utc is not None:
        as_of = _parse_utc_timestamp(as_of_utc)
        normalized = normalized[normalized["event_time"] <= as_of]
    return normalized.sort_values(["station_id", "event_time"]).reset_index(drop=True)


def read_available_labels(
    labels_path: Path,
    as_of_utc: str | pd.Timestamp,
    *,
    drop_missing: bool = True,
    target_end_utc: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Read delayed labels that are already available at or before ``as_of_utc``.

    By default (``drop_missing=True``), rows with missing ``actual_pm25_ug_m3`` (``NaN``)
    are excluded so scoring and retraining only use valid ground-truth measurements
    per ``docs/CONTRACTS.md`` §1.3 & §5. Pass ``target_end_utc`` (e.g. ``end_utc - 72h``)
    to restrict evaluation to the common target window shared across delay tiers.
    """
    as_of = _parse_utc_timestamp(as_of_utc)
    frame = _read_parquet_source(labels_path, LABEL_COLUMNS)
    if frame.empty:
        return pd.DataFrame(columns=LABEL_COLUMNS)
    frame = frame.copy()
    frame["station_id"] = frame["station_id"].astype("string").str.strip()
    frame["target_time"] = pd.to_datetime(frame["target_time"], utc=True)
    frame["label_available_at"] = pd.to_datetime(frame["label_available_at"], utc=True)
    frame["actual_pm25_ug_m3"] = pd.to_numeric(frame["actual_pm25_ug_m3"], errors="coerce")
    matured = frame[frame["label_available_at"] <= as_of]
    if target_end_utc is not None:
        cutoff = _parse_utc_timestamp(target_end_utc)
        matured = matured[matured["target_time"] < cutoff]
    if drop_missing:
        matured = matured[matured["actual_pm25_ug_m3"].notna()]
    return (
        matured[LABEL_COLUMNS]
        .sort_values(["label_available_at", "target_time", "station_id"])
        .reset_index(drop=True)
    )


def join_predictions_with_available_labels(
    predictions: pd.DataFrame,
    labels_path: Path,
    as_of_utc: str | pd.Timestamp,
    *,
    target_end_utc: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Match forecast predictions against matured, non-null labels on ``(station_id, target_time)``.

    When comparing ``0h``, ``24h``, and ``72h`` delay policies over ``[start_utc, end_utc)``,
    pass ``target_end_utc=compute_common_target_cutoff(end_utc, 72)`` so only forecasts with
    ``target_time < end_utc - 72h`` are scored across all three delay settings.
    """
    missing_cols = {"station_id", "target_time"} - set(predictions.columns)
    if missing_cols:
        raise ValueError(f"predictions missing required columns: {sorted(missing_cols)}")
    preds = predictions.copy()
    preds["station_id"] = preds["station_id"].astype("string").str.strip()
    preds["target_time"] = pd.to_datetime(preds["target_time"], utc=True)
    if target_end_utc is not None:
        cutoff = _parse_utc_timestamp(target_end_utc)
        preds = preds[preds["target_time"] < cutoff]

    available = read_available_labels(
        labels_path, as_of_utc, drop_missing=True, target_end_utc=target_end_utc
    )
    if preds.empty or available.empty:
        merged = preds.iloc[:0].copy()
        for col in ("actual_pm25_ug_m3", "label_available_at", "delay_hours"):
            if col not in merged.columns:
                merged[col] = pd.Series(dtype="float64" if col == "actual_pm25_ug_m3" else "object")
        return merged

    return preds.merge(
        available,
        on=["station_id", "target_time"],
        how="inner",
        validate="many_to_one",
    ).reset_index(drop=True)


def build_parser(*, suppress_defaults: bool = False) -> argparse.ArgumentParser:
    def _opt(default_val: Any) -> dict[str, Any]:
        return {"default": argparse.SUPPRESS} if suppress_defaults else {"default": default_val}

    def _flag() -> dict[str, Any]:
        return (
            {"action": "store_true", "default": argparse.SUPPRESS}
            if suppress_defaults
            else {"action": "store_true"}
        )

    parser = argparse.ArgumentParser(
        description=(
            "Replay hourly 8-column air-quality/weather observations via load_observations() "
            "(Beijing MinIO, Vietnam) or local CSV/Parquet and emit delayed actual PM2.5 labels."
        )
    )
    parser.add_argument(
        "--source",
        **_opt("beijing"),
        help=(
            "Configured source name in --sources-config ('beijing', 'vietnam_sample', 'vietnam'; "
            "aliases 'minio' -> 'beijing', 'vietnam-csv' for custom CSVs, or 'local-parquet')."
        ),
    )
    parser.add_argument(
        "--sources-config",
        type=Path,
        **_opt(DEFAULT_SOURCES_CONFIG),
        help="Path to sources.toml configuration file (default: ingest/sources.toml).",
    )
    parser.add_argument(
        "--window-config",
        type=Path,
        **_opt(DEFAULT_WINDOW_CONFIG),
        help=(
            "Path to preconfigured evaluation windows TOML "
            "(default: ingest/replay_windows_2016.toml)."
        ),
    )
    parser.add_argument(
        "--window",
        **_opt(None),
        help=(
            "Preconfigured window key from --window-config (e.g. q1, q2, q3, q4, or all). "
            "Runs all configured delays (0h, 24h, 72h) unless --delay-hours is set."
        ),
    )
    parser.add_argument(
        "--all-delays",
        **_flag(),
        help="Explicitly run all configured delays (0h, 24h, 72h) for the selected --window.",
    )
    parser.add_argument(
        "--list-windows",
        **_flag(),
        help="List preconfigured evaluation windows from --window-config and exit.",
    )
    parser.add_argument(
        "--local-path",
        type=Path,
        **_opt(None),
        help="Local Parquet directory/file or 8-column CSV (for --source local-parquet).",
    )
    parser.add_argument(
        "--pm25-csv",
        type=Path,
        **_opt(None),
        help="Custom Vietnam PM2.5 CSV path (optional override for --source vietnam-csv).",
    )
    parser.add_argument(
        "--weather-csv",
        type=Path,
        **_opt(None),
        help="Custom Vietnam weather CSV path (optional override for --source vietnam-csv).",
    )
    parser.add_argument(
        "--start",
        **_opt(DEFAULT_START_UTC),
        help=f"Replay start timestamp in ISO 8601 UTC (default: {DEFAULT_START_UTC}).",
    )
    parser.add_argument(
        "--end",
        **_opt(DEFAULT_END_UTC),
        help=f"Replay end timestamp in ISO 8601 UTC, exclusive (default: {DEFAULT_END_UTC}).",
    )
    parser.add_argument(
        "--delay-hours",
        type=int,
        **_opt(DEFAULT_DELAY_HOURS),
        help="Label delay in hours, e.g. 0, 24, or 72 (default: 24).",
    )
    parser.add_argument(
        "--horizon-hours",
        type=int,
        **_opt(DEFAULT_FORECAST_HORIZON_HOURS),
        help="Forecast horizon in hours (default: 1).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        **_opt(0.0),
        help="Simulated hours per real second; 0 runs as fast as possible (default: 0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        **_opt(Path("data/raw/replay/beijing_2016_q1")),
        help="Directory for output Parquet files and replay_manifest.json.",
    )
    parser.add_argument(
        "--write-per-hour",
        **_flag(),
        help="Also write one Parquet file per simulated hour under hourly_batches/ & delayed_labels/.",
    )
    parser.add_argument(
        "--upload-minio",
        **_flag(),
        help="Upload output Parquet files and replay_manifest.json to MinIO staging bucket.",
    )
    parser.add_argument(
        "--staging-bucket",
        **_opt(DEFAULT_STAGING_BUCKET),
        help="MinIO staging bucket for --upload-minio (default: staging).",
    )
    parser.add_argument(
        "--minio-prefix",
        **_opt("replay/beijing_2016_q1"),
        help="Object prefix inside the MinIO staging bucket.",
    )
    return parser


def _load_observations_for_cli(
    parser: argparse.ArgumentParser,
    *,
    source: str,
    sources_config: Path,
    local_path: Path | None,
    pm25_csv: Path | None,
    weather_csv: Path | None,
    start_utc: str,
    end_utc: str,
    horizon_hours: int,
) -> tuple[pd.DataFrame, str]:
    if source == "local-parquet":
        if local_path is None:
            parser.error("--local-path is required when --source local-parquet")
        observations = load_from_local_parquet(
            local_path,
            start_utc,
            end_utc,
            forecast_horizon_hours=horizon_hours,
        )
        return observations, f"local:{local_path}"

    if source == "vietnam-csv" and (pm25_csv or weather_csv):
        resolved_pm25 = pm25_csv or (PROJECT_ROOT / "data/sample/openaq_pm25_hanoi_hcmc.csv")
        resolved_weather = weather_csv or (
            PROJECT_ROOT / "data/sample/openmeteo_weather_hanoi_hcmc.csv"
        )
        observations = load_vietnam_csvs(
            resolved_pm25,
            resolved_weather,
            start_utc,
            end_utc,
            forecast_horizon_hours=horizon_hours,
        )
        return observations, "vietnam_csv"

    source_name = {
        "minio": "beijing",
        "vietnam-csv": "vietnam_sample",
    }.get(source, source)
    observations = load_source_for_replay(
        source_name,
        start_utc,
        end_utc,
        sources_config=sources_config,
        forecast_horizon_hours=horizon_hours,
    )
    return observations, f"source:{source_name}"


def _log_replay_summary(summary: ReplaySummary) -> None:
    logger.info(
        "Replay complete (%s): %d hours, %d batch rows, %d released labels "
        "(%d valid, %d missing NaN; %d pending due to %dh delay; "
        "common 72h eval cutoff < %s) -> %s",
        summary.source_type,
        summary.total_hours_simulated,
        summary.total_batch_rows,
        summary.total_released_labels,
        summary.total_valid_released_labels,
        summary.total_missing_released_labels,
        summary.total_pending_labels,
        summary.delay_hours,
        summary.common_eval_target_cutoff_utc,
        summary.output_dir,
    )


def main(argv: list[str] | None = None) -> ReplaySummary | list[ReplaySummary]:
    parser = build_parser()
    args = parser.parse_args(argv)
    explicit = set(vars(build_parser(suppress_defaults=True).parse_args(argv)))
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    if args.list_windows:
        try:
            specs = load_replay_window_configs(args.window_config)
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            parser.error(str(exc))
        for spec in specs.values():
            delays_str = ", ".join(f"{d}h" for d in spec.delays_hours)
            print(
                f"{spec.name}: [{spec.start_utc}, {spec.end_utc}) | "
                f"cutoff < {spec.common_eval_target_cutoff_utc} | "
                f"delays=({delays_str}) | out={spec.output_dir_template}"
            )
        return []

    if args.window is not None:
        if "start" in explicit or "end" in explicit:
            parser.error("--start and --end cannot be combined with --window")
        if "all_delays" in explicit and "delay_hours" in explicit:
            parser.error("--all-delays cannot be combined with --delay-hours")

        delays = [args.delay_hours] if "delay_hours" in explicit else None
        try:
            runs = expand_replay_window_runs(
                args.window_config,
                window=args.window,
                delays=delays,
            )
        except (OSError, ValueError, tomllib.TOMLDecodeError) as exc:
            parser.error(str(exc))

        multi_window = len({spec.name for spec, _ in runs}) > 1
        if len(runs) > 1 and "output_dir" in explicit:
            tpl = str(args.output_dir)
            if "{delay}" not in tpl or (multi_window and "{window}" not in tpl):
                parser.error(
                    "--output-dir must include {delay} (and {window} for --window all) "
                    "when running multiple replay configs"
                )
        if len(runs) > 1 and args.upload_minio and "minio_prefix" in explicit:
            prefix_tpl = str(args.minio_prefix)
            if "{delay}" not in prefix_tpl or (multi_window and "{window}" not in prefix_tpl):
                parser.error(
                    "--minio-prefix must include {delay} (and {window} for --window all) "
                    "when uploading multiple replay configs"
                )

        cached_obs: dict[tuple[str, str, str, int], tuple[pd.DataFrame, str]] = {}
        summaries: list[ReplaySummary] = []
        for spec, delay_hours in runs:
            effective_source = args.source if "source" in explicit else spec.source
            effective_horizon = (
                args.horizon_hours if "horizon_hours" in explicit else spec.horizon_hours
            )
            cache_key = (effective_source, spec.start_utc, spec.end_utc, effective_horizon)
            if cache_key not in cached_obs:
                cached_obs[cache_key] = _load_observations_for_cli(
                    parser,
                    source=effective_source,
                    sources_config=args.sources_config,
                    local_path=args.local_path,
                    pm25_csv=args.pm25_csv,
                    weather_csv=args.weather_csv,
                    start_utc=spec.start_utc,
                    end_utc=spec.end_utc,
                    horizon_hours=effective_horizon,
                )
            observations, source_type = cached_obs[cache_key]

            if "output_dir" in explicit:
                out_dir = Path(str(args.output_dir).format(window=spec.name, delay=delay_hours))
            else:
                out_dir = spec.output_dir_for_delay(delay_hours)

            if "minio_prefix" in explicit:
                minio_prefix = str(args.minio_prefix).format(window=spec.name, delay=delay_hours)
            else:
                minio_prefix = spec.minio_prefix_for_delay(delay_hours)

            summary = run_replay(
                observations,
                out_dir,
                start_utc=spec.start_utc,
                end_utc=spec.end_utc,
                source_type=source_type,
                delay_hours=delay_hours,
                forecast_horizon_hours=effective_horizon,
                speed=args.speed,
                write_per_hour_files=args.write_per_hour,
                upload_minio=args.upload_minio,
                staging_bucket=args.staging_bucket,
                minio_prefix=minio_prefix,
            )
            _log_replay_summary(summary)
            summaries.append(summary)

        return summaries[0] if len(summaries) == 1 else summaries

    if "all_delays" in explicit:
        parser.error("--all-delays requires --window")

    observations, source_type = _load_observations_for_cli(
        parser,
        source=args.source,
        sources_config=args.sources_config,
        local_path=args.local_path,
        pm25_csv=args.pm25_csv,
        weather_csv=args.weather_csv,
        start_utc=args.start,
        end_utc=args.end,
        horizon_hours=args.horizon_hours,
    )
    summary = run_replay(
        observations,
        args.output_dir,
        start_utc=args.start,
        end_utc=args.end,
        source_type=source_type,
        delay_hours=args.delay_hours,
        forecast_horizon_hours=args.horizon_hours,
        speed=args.speed,
        write_per_hour_files=args.write_per_hour,
        upload_minio=args.upload_minio,
        staging_bucket=args.staging_bucket,
        minio_prefix=args.minio_prefix,
    )
    _log_replay_summary(summary)
    return summary


if __name__ == "__main__":
    main()
