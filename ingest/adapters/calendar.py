"""Read calendar events from configured holiday seed CSV and optional agent overlay files."""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path

import pandas as pd

from ingest.calendar_contract import (
    filter_calendar,
    merge_seed_and_agent,
    resolve_agent_duplicates,
    validate_calendar_table,
)
from ingest.pipeline_config import PROJECT_ROOT

SUPPORTED_SUFFIXES = {".csv", ".parquet"}


def _resolve_path(raw_path: str) -> Path:
    path = Path(raw_path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _read_calendar_file(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix == ".csv":
        frame = pd.read_csv(path, dtype="string")
    elif suffix == ".parquet":
        frame = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported calendar file format: {path}")
    # Tier 1: every individual file must be non-empty, valid, and unique on (date, city).
    return validate_calendar_table(frame, allow_empty=False)


def _load_extra_dir(extra_dir: Path) -> pd.DataFrame | None:
    if not extra_dir.exists():
        return None
    if not extra_dir.is_dir():
        raise ValueError(f"Calendar extra_dir is not a directory: {extra_dir}")
    files = sorted(
        path
        for path in extra_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )
    if not files:
        return None
    batches = [_read_calendar_file(path) for path in files]
    combined = pd.concat(batches, ignore_index=True)
    # Tier 2: deduplicate across agent files (weather_alert > event > holiday, latest fetched).
    return resolve_agent_duplicates(combined)


def read_calendar(
    settings: dict,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    cities: Collection[str] | None = None,
) -> pd.DataFrame:
    """Load merged static seed and optional agent calendar events for a configured source."""
    seed_path = _resolve_path(settings["seed_csv"])
    if not seed_path.is_file():
        raise ValueError(f"Calendar seed file not found: {seed_path}")
    seed = _read_calendar_file(seed_path)

    extra_setting = settings.get("extra_dir")
    agent = _load_extra_dir(_resolve_path(extra_setting)) if extra_setting else None

    # Tier 3: static seed holidays always take precedence over agent rows.
    merged = merge_seed_and_agent(seed, agent)
    return filter_calendar(merged, start_date=start_date, end_date=end_date, cities=cities)
