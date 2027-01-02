"""Schema normalization, quality checks, and deduplication for calendar events."""

from __future__ import annotations

import datetime
import re
from collections.abc import Collection, Mapping
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

REQUIRED_CALENDAR_COLUMNS = ["date", "city", "type", "name", "source"]
OPTIONAL_CALENDAR_COLUMNS = ["source_url", "fetched_at_utc"]
CALENDAR_COLUMNS = [*REQUIRED_CALENDAR_COLUMNS, *OPTIONAL_CALENDAR_COLUMNS]
VALID_CALENDAR_TYPES = ("holiday", "event", "weather_alert")
AGENT_TYPE_PRIORITY = {"weather_alert": 0, "event": 1, "holiday": 2}
CITY_TIMEZONES: dict[str, str] = {
    "Beijing": "Asia/Shanghai",
    "Hanoi": "Asia/Ho_Chi_Minh",
    "HCMC": "Asia/Ho_Chi_Minh",
    "ChiangMai": "Asia/Bangkok",
}
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _empty_calendar_frame() -> pd.DataFrame:
    """Return an empty DataFrame matching the 7-column string calendar contract."""
    return pd.DataFrame({col: pd.Series(dtype="string") for col in CALENDAR_COLUMNS})


def _is_scalar_na(value: object) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float) and pd.isna(value):
        return True
    return False


def _parse_iso_date_value(value: object) -> str:
    """Validate and format a single local calendar date strictly as YYYY-MM-DD."""
    if _is_scalar_na(value):
        raise ValueError("calendar date contains null/empty values")
    if isinstance(value, pd.Timestamp):
        if pd.isna(value):
            raise ValueError("calendar date contains null/empty values")
        if (
            value.hour != 0
            or value.minute != 0
            or value.second != 0
            or value.microsecond != 0
            or value.nanosecond != 0
        ):
            raise ValueError(f"calendar date must not include time component: {value!r}")
        return value.strftime("%Y-%m-%d")
    if isinstance(value, datetime.datetime):
        if value.hour != 0 or value.minute != 0 or value.second != 0 or value.microsecond != 0:
            raise ValueError(f"calendar date must not include time component: {value!r}")
        return value.strftime("%Y-%m-%d")
    if isinstance(value, datetime.date):
        return value.isoformat()
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("calendar date contains null/empty values")
        if not _ISO_DATE_RE.fullmatch(text):
            raise ValueError(f"Invalid calendar date format {text!r}; expected YYYY-MM-DD")
        try:
            datetime.date.fromisoformat(text)
        except ValueError as error:
            raise ValueError(f"Invalid calendar date {text!r}: {error}") from error
        return text
    raise ValueError(f"Unsupported calendar date value: {value!r}")


def _normalize_dates(values: pd.Series) -> pd.Series:
    """Normalize date values (string, date32, or midnight datetime) to YYYY-MM-DD strings."""
    if pd.api.types.is_datetime64_any_dtype(values):
        if values.isna().any():
            raise ValueError("calendar date contains null/empty values")
        if not (values == values.dt.normalize()).all():
            raise ValueError("calendar date must not include time component")
        return values.dt.strftime("%Y-%m-%d").astype("string")
    parsed = [_parse_iso_date_value(item) for item in values]
    return pd.Series(parsed, index=values.index, dtype="string")


def _normalize_string_series(values: pd.Series) -> pd.Series:
    """Trim whitespace and convert empty strings to pd.NA."""
    cleaned = values.astype("string").str.strip()
    return cleaned.mask(cleaned == "", pd.NA)


def _normalize_fetched_at_utc(values: pd.Series) -> pd.Series:
    """Normalize optional timezone-aware fetched_at_utc values to ISO-8601 UTC strings."""
    if isinstance(values.dtype, pd.DatetimeTZDtype):
        utc_values = values.dt.tz_convert("UTC")
        formatted = [
            pd.NA if pd.isna(ts) else ts.strftime("%Y-%m-%dT%H:%M:%SZ") for ts in utc_values
        ]
        return pd.Series(formatted, index=values.index, dtype="string")
    if pd.api.types.is_datetime64_any_dtype(values):
        if values.notna().any():
            raise ValueError("fetched_at_utc must contain timezone-aware UTC timestamps")
        return pd.Series([pd.NA] * len(values), index=values.index, dtype="string")

    formatted: list[str | object] = []
    for item in values:
        if _is_scalar_na(item):
            formatted.append(pd.NA)
            continue
        if isinstance(item, str):
            text = item.strip()
            if not text:
                formatted.append(pd.NA)
                continue
            raw_value: object = text
        else:
            raw_value = item
        try:
            ts = pd.Timestamp(raw_value)
        except (TypeError, ValueError) as error:
            raise ValueError(f"Invalid fetched_at_utc timestamp {item!r}: {error}") from error
        if pd.isna(ts) or ts.tzinfo is None:
            raise ValueError(
                f"fetched_at_utc must contain timezone-aware UTC timestamps, got {item!r}"
            )
        formatted.append(ts.tz_convert("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))
    return pd.Series(formatted, index=values.index, dtype="string")


def _normalize_without_sort(frame: pd.DataFrame) -> pd.DataFrame:
    """Normalize schema and column values while preserving incoming row order."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"Expected pandas DataFrame, got {type(frame).__name__}")
    missing = [col for col in REQUIRED_CALENDAR_COLUMNS if col not in frame.columns]
    if missing:
        raise ValueError(f"Missing required calendar columns: {missing}")

    table = frame.copy()
    for col in OPTIONAL_CALENDAR_COLUMNS:
        if col not in table.columns:
            table[col] = pd.NA
    table = table[CALENDAR_COLUMNS].copy()

    if table.empty:
        return _empty_calendar_frame()

    table["date"] = _normalize_dates(table["date"])
    for col in ("city", "type", "name", "source", "source_url"):
        table[col] = _normalize_string_series(table[col])
    table["fetched_at_utc"] = _normalize_fetched_at_utc(table["fetched_at_utc"])
    return table


def _validate_required_and_types(table: pd.DataFrame) -> None:
    """Ensure required columns are non-null and type belongs to VALID_CALENDAR_TYPES."""
    for col in REQUIRED_CALENDAR_COLUMNS:
        null_count = int(table[col].isna().sum())
        if null_count:
            raise ValueError(f"calendar column {col!r} contains {null_count} null/empty value(s)")

    invalid_mask = ~table["type"].isin(VALID_CALENDAR_TYPES)
    if invalid_mask.any():
        bad_values = sorted(set(table.loc[invalid_mask, "type"].tolist()))
        raise ValueError(
            f"Invalid calendar type value(s): {bad_values}; expected one of {VALID_CALENDAR_TYPES}"
        )


def normalize_calendar_table(frame: pd.DataFrame) -> pd.DataFrame:
    """Return a normalized 7-column calendar table sorted by (date, city)."""
    table = _normalize_without_sort(frame)
    if table.empty:
        return table
    return table.sort_values(["date", "city"], kind="stable").reset_index(drop=True)


def validate_calendar_table(frame: pd.DataFrame, *, allow_empty: bool = False) -> pd.DataFrame:
    """Validate schema, required non-null values, valid types, and unique (date, city) keys."""
    table = normalize_calendar_table(frame)
    if table.empty:
        if not allow_empty:
            raise ValueError("empty calendar batch (0 rows)")
        return table

    _validate_required_and_types(table)

    dup_mask = table.duplicated(subset=["date", "city"], keep=False)
    if dup_mask.any():
        dup_pairs = list(
            table.loc[dup_mask, ["date", "city"]]
            .drop_duplicates()
            .head(5)
            .itertuples(index=False, name=None)
        )
        raise ValueError(f"Duplicate (date, city) calendar keys: {dup_pairs}")
    return table


def resolve_agent_duplicates(frame: pd.DataFrame) -> pd.DataFrame:
    """Deduplicate rows across multiple agent files using Tier-2 priority rules.

    Priority order:
    1. type: weather_alert > event > holiday
    2. latest fetched_at_utc (rows with timestamp beat rows without timestamp)
    3. later row order (reflecting later sorted file path)
    """
    work = _normalize_without_sort(frame)
    if work.empty:
        return _empty_calendar_frame()

    _validate_required_and_types(work)

    work["_priority"] = work["type"].map(AGENT_TYPE_PRIORITY)
    parsed_ts = pd.to_datetime(work["fetched_at_utc"], utc=True, errors="coerce")
    work["_has_fetched"] = parsed_ts.notna()
    work["_fetched_ts"] = parsed_ts.fillna(pd.Timestamp("1970-01-01T00:00:00Z"))
    work["_seq"] = range(len(work))

    deduped = (
        work.sort_values(
            ["date", "city", "_priority", "_has_fetched", "_fetched_ts", "_seq"],
            ascending=[True, True, True, False, False, False],
            kind="stable",
        )
        .drop_duplicates(subset=["date", "city"], keep="first")
        .drop(columns=["_priority", "_has_fetched", "_fetched_ts", "_seq"])
        .sort_values(["date", "city"], kind="stable")
        .reset_index(drop=True)
    )
    return deduped


def merge_seed_and_agent(seed: pd.DataFrame, agent: pd.DataFrame | None) -> pd.DataFrame:
    """Merge static seed rows with deduplicated agent rows (Tier-3: seed always wins)."""
    seed_clean = validate_calendar_table(seed, allow_empty=False)
    if agent is None or agent.empty:
        return seed_clean

    agent_clean = validate_calendar_table(agent, allow_empty=True)
    if agent_clean.empty:
        return seed_clean

    combined = pd.concat(
        [seed_clean.assign(_is_seed=0), agent_clean.assign(_is_seed=1)],
        ignore_index=True,
    )
    merged = (
        combined.sort_values(
            ["date", "city", "_is_seed"], ascending=[True, True, True], kind="stable"
        )
        .drop_duplicates(subset=["date", "city"], keep="first")
        .drop(columns=["_is_seed"])
    )
    return validate_calendar_table(merged, allow_empty=False)


def filter_calendar(
    frame: pd.DataFrame,
    *,
    start_date: str | None = None,
    end_date: str | None = None,
    cities: Collection[str] | None = None,
) -> pd.DataFrame:
    """Filter calendar rows inclusively by local ISO date range and city collection."""
    start = _parse_iso_date_value(start_date) if start_date is not None else None
    end = _parse_iso_date_value(end_date) if end_date is not None else None
    if start is not None and end is not None and start > end:
        raise ValueError(f"start_date ({start}) must be <= end_date ({end})")

    city_set: set[str] | None = None
    if cities is not None:
        if isinstance(cities, (str, bytes)) or not isinstance(cities, Collection):
            raise ValueError("cities must be a list/sequence of city names, not a string")
        normalized_cities: set[str] = set()
        for city in cities:
            if not isinstance(city, str) or not city.strip():
                raise ValueError(f"Invalid city filter value: {city!r}")
            normalized_cities.add(city.strip())
        city_set = normalized_cities

    if frame.empty:
        return _empty_calendar_frame()

    mask = pd.Series(True, index=frame.index)
    if start is not None:
        mask &= frame["date"] >= start
    if end is not None:
        mask &= frame["date"] <= end
    if city_set is not None:
        mask &= frame["city"].isin(city_set)
    return frame.loc[mask].reset_index(drop=True)


def utc_to_local_date(event_times: pd.Series, timezone: str) -> pd.Series:
    """Convert timezone-aware timestamps to local ISO YYYY-MM-DD dates in ``timezone``."""
    try:
        zone = ZoneInfo(timezone)
    except (ZoneInfoNotFoundError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid IANA timezone: {timezone!r}") from error

    if event_times.empty:
        return pd.Series(dtype="string", index=event_times.index)

    if isinstance(event_times.dtype, pd.DatetimeTZDtype):
        if event_times.isna().any():
            raise ValueError("event_time must contain timezone-aware timestamps")
        utc_times = event_times.dt.tz_convert("UTC")
    elif pd.api.types.is_datetime64_any_dtype(event_times):
        raise ValueError("event_time must contain timezone-aware timestamps")
    else:
        for item in event_times:
            if _is_scalar_na(item):
                raise ValueError("event_time must contain timezone-aware timestamps")
            try:
                ts = pd.Timestamp(item)
            except (TypeError, ValueError) as error:
                raise ValueError(f"Invalid event_time timestamp {item!r}: {error}") from error
            if pd.isna(ts) or ts.tzinfo is None:
                raise ValueError("event_time must contain timezone-aware timestamps")
        utc_times = pd.to_datetime(event_times, utc=True, format="mixed", errors="raise")

    local_times = utc_times.dt.tz_convert(zone)
    return local_times.dt.strftime("%Y-%m-%d").astype("string")


def join_calendar_events(
    observations: pd.DataFrame,
    calendar: pd.DataFrame,
    *,
    city_timezones: Mapping[str, str] = CITY_TIMEZONES,
) -> pd.DataFrame:
    """Left-join calendar rows to UTC observations using each city's local calendar date."""
    missing = [col for col in ("event_time", "city") if col not in observations.columns]
    if missing:
        raise ValueError(f"Missing required observation columns for calendar join: {missing}")

    calendar_clean = validate_calendar_table(calendar, allow_empty=True).rename(
        columns={"date": "local_date"}
    )

    obs = observations.copy()
    obs["city"] = _normalize_string_series(obs["city"])
    if obs["city"].isna().any():
        raise ValueError("observation column 'city' contains null/empty values")

    distinct_cities = sorted(set(obs["city"].tolist()))
    missing_tz = [city for city in distinct_cities if city not in city_timezones]
    if missing_tz:
        raise ValueError(f"Missing timezone configuration for city/cities: {missing_tz}")

    local_dates = pd.Series(pd.NA, index=obs.index, dtype="string")
    for city in distinct_cities:
        mask = obs["city"] == city
        local_dates.loc[mask] = utc_to_local_date(obs.loc[mask, "event_time"], city_timezones[city])
    obs["local_date"] = local_dates

    return obs.merge(
        calendar_clean,
        on=["local_date", "city"],
        how="left",
        validate="many_to_one",
    )
