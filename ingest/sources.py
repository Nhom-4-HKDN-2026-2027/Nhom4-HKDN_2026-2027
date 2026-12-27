"""Load a configured observation or calendar batch and report admission failures."""

import logging
import tomllib
from collections.abc import Collection
from importlib import import_module
from pathlib import Path

import pandas as pd

from ingest.calendar_contract import validate_calendar_table
from ingest.feature_contract import FEATURE_COLUMNS, normalize_feature_table
from ingest.fetch_openaq import _validate_window

logger = logging.getLogger(__name__)


def _load_source_settings(source: str, config: Path) -> tuple[str, dict]:
    with Path(config).open("rb") as handle:
        sources = tomllib.load(handle).get("sources")
    if not isinstance(sources, dict):
        raise ValueError(f"Missing [sources] table in {config}")
    if source not in sources:
        raise ValueError(f"unknown source {source!r}; choose from {sorted(sources)}")
    settings = sources[source].copy()
    name = settings.pop("adapter", None)
    if not isinstance(name, str) or not name.isidentifier():
        raise ValueError(f"Invalid adapter module for {source!r}: {name!r}")
    return name, settings


def _admit_calendar(frame: pd.DataFrame, *, allow_empty: bool) -> pd.DataFrame:
    return validate_calendar_table(frame, allow_empty=allow_empty)


def _admit(frame):
    batch = normalize_feature_table(frame)
    if batch.empty:
        raise ValueError("empty batch (0 rows)")
    limits = {
        "pm25_ug_m3": (0, None),
        "relative_humidity_pct": (0, 100),
        "wind_speed_m_s": (0, None),
        "wind_direction_deg": (0, 360),
        "precipitation_mm": (0, None),
    }
    for column, (low, high) in limits.items():
        values = batch[column]
        invalid = values < low
        if high is not None:
            invalid |= values > high
        if invalid.any():
            raise ValueError(
                f"{column} outside physical range in {invalid.sum()}/{len(batch)} rows"
            )
    numeric = batch[FEATURE_COLUMNS[2:]]
    for column in numeric.columns:
        col_missing = int(numeric[column].isna().sum())
        if col_missing * 2 > len(batch):
            raise ValueError(f"{column} missing {col_missing}/{len(batch)} rows exceed 50%")
    missing = int(numeric.isna().sum().sum())
    if missing * 10 > numeric.size:
        raise ValueError(f"missing numeric cells {missing}/{numeric.size} exceed 10%")
    return batch


def load_observations(
    source: str, config: Path, *, start_utc: str | None = None, end_utc: str | None = None
) -> pd.DataFrame:
    """Return admitted observations for one source and an optional half-open UTC window."""
    name, settings = _load_source_settings(source, config)
    reader = import_module(f"ingest.adapters.{name}").read_observations
    if (start_utc is None) != (end_utc is None):
        raise ValueError("Provide both start_utc and end_utc")
    start, end = (None, None) if start_utc is None else _validate_window(start_utc, end_utc)
    frame = None
    try:
        frame = reader(settings, start_utc=start, end_utc=end)
        return _admit(frame)
    except (KeyError, TypeError, ValueError) as error:
        logger.error(
            "data_quality_alert source=%s start=%s end=%s rows=%s reason=%s",
            source,
            start,
            end,
            len(frame) if frame is not None else "unknown",
            error,
        )
        if isinstance(error, KeyError):
            raise ValueError(
                f"Missing setting, manifest field or column for {source}: {error}"
            ) from error
        raise


def load_calendar(
    source: str,
    config: Path,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    cities: Collection[str] | None = None,
) -> pd.DataFrame:
    """Return admitted calendar rows (one row per date and city) for a configured source."""
    name, settings = _load_source_settings(source, config)
    module = import_module(f"ingest.adapters.{name}")
    reader = getattr(module, "read_calendar", None)
    if reader is None:
        raise ValueError(f"Adapter {name!r} for source {source!r} does not implement read_calendar")
    has_filter = any(arg is not None for arg in (start_date, end_date, cities))
    frame = None
    try:
        frame = reader(settings, start_date=start_date, end_date=end_date, cities=cities)
        return _admit_calendar(frame, allow_empty=has_filter)
    except (KeyError, TypeError, ValueError) as error:
        logger.error(
            "data_quality_alert source=%s start=%s end=%s rows=%s reason=%s",
            source,
            start_date,
            end_date,
            len(frame) if frame is not None else "unknown",
            error,
        )
        if isinstance(error, KeyError):
            raise ValueError(f"Missing setting or calendar column for {source}: {error}") from error
        raise
