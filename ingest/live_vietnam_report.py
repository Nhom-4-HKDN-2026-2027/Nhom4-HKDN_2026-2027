"""48-hour operational reporting for live Vietnam ingestion (Cloudflare R2 default).

Because GitHub Actions runners are ephemeral and each hourly run uploads an overlapping
lookback window to Cloudflare R2, ``generate_ingest_report`` reads directly from R2 by
default (``from_r2=True``) and deduplicates observations on ``(station_id, event_time)``
across runs before computing rows/hour, missing % per station, and failed API calls.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from ingest.live_vietnam_client import _format_utc
from ingest.live_vietnam_storage import (
    DEFAULT_OUTPUT_DIR,
    DEFAULT_R2_PREFIX,
    load_local_observations_and_runs,
    load_r2_observations_and_runs,
)

DEFAULT_REPORT_HOURS = 48


def generate_ingest_report(
    *,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    hours: int = DEFAULT_REPORT_HOURS,
    from_r2: bool = True,
    r2_prefix: str = DEFAULT_R2_PREFIX,
    r2_client: Any = None,
    r2_bucket: str | None = None,
) -> dict[str, Any]:
    """Compute rows/hour, missing % per station, and failed API calls over the last ``hours``.

    Defaults to ``from_r2=True`` so reports reflect all hourly snapshots persisted to R2
    across ephemeral GitHub Actions runs, deduplicated on ``(station_id, event_time)``.
    """
    if hours < 1:
        raise ValueError("hours must be >= 1")

    source_label = "r2" if from_r2 else "local"
    if from_r2:
        obs, runs, raw_snapshot_rows = load_r2_observations_and_runs(
            r2_prefix=r2_prefix, s3_client=r2_client, bucket=r2_bucket
        )
    else:
        obs, runs, raw_snapshot_rows = load_local_observations_and_runs(output_dir)

    if obs.empty:
        return {
            "source": source_label,
            "hours_requested": hours,
            "hours_covered": 0,
            "span_hours": 0,
            "window_start_utc": None,
            "window_end_exclusive_utc": None,
            "total_runs": len(runs),
            "raw_snapshot_rows": raw_snapshot_rows,
            "deduplicated_total_rows": 0,
            "total_rows": 0,
            "avg_rows_per_hour": 0.0,
            "min_rows_per_hour": 0,
            "max_rows_per_hour": 0,
            "missing_per_station": {},
            "total_failed_calls": sum(int(r.get("failed_calls_count", 0)) for r in runs),
            "failed_calls_by_source": {},
        }

    deduplicated_total_rows = int(len(obs))
    max_ts = obs["event_time"].max()
    window_end = max_ts + pd.Timedelta(hours=1)
    earliest_allowed = window_end - pd.Timedelta(hours=hours)
    subset = obs.loc[obs["event_time"] >= earliest_allowed].copy()

    min_ts = max(earliest_allowed, obs["event_time"].min())
    span_hours = int((window_end - min_ts) / pd.Timedelta(hours=1))
    hourly_counts = subset.groupby("event_time")["station_id"].count()
    distinct_hours = int(hourly_counts.shape[0])

    missing_per_station: dict[str, dict[str, Any]] = {}
    for station_id in sorted(subset["station_id"].unique()):
        st_rows = subset.loc[subset["station_id"] == station_id]
        valid_pm25 = int(st_rows["pm25_ug_m3"].notna().sum())
        missing_pm25 = max(0, span_hours - valid_pm25)
        missing_pct = round((100.0 * missing_pm25 / span_hours), 2) if span_hours > 0 else 0.0
        missing_per_station[str(station_id)] = {
            "expected_hours": span_hours,
            "recorded_rows": int(len(st_rows)),
            "valid_pm25_hours": valid_pm25,
            "missing_pm25_hours": missing_pm25,
            "missing_pct": missing_pct,
        }

    relevant_runs: list[dict[str, Any]] = []
    seen_run_ids: set[str] = set()
    for run in runs:
        rid = str(run.get("run_id", ""))
        if rid and rid in seen_run_ids:
            continue
        run_end = pd.to_datetime(run.get("window_end_utc"), utc=True, errors="coerce")
        run_start = pd.to_datetime(run.get("window_start_utc"), utc=True, errors="coerce")
        if pd.notna(run_end) and pd.notna(run_start):
            if run_end <= min_ts or run_start >= window_end:
                continue
        if rid:
            seen_run_ids.add(rid)
        relevant_runs.append(run)

    failed_by_source: dict[str, int] = {}
    total_failed = 0
    for run in relevant_runs:
        calls = run.get("failed_calls") or []
        total_failed += len(calls)
        for item in calls:
            src = str(item.get("source", "unknown"))
            failed_by_source[src] = failed_by_source.get(src, 0) + 1

    return {
        "source": source_label,
        "hours_requested": hours,
        "hours_covered": distinct_hours,
        "span_hours": span_hours,
        "window_start_utc": _format_utc(min_ts),
        "window_end_exclusive_utc": _format_utc(window_end),
        "total_runs": len(relevant_runs),
        "raw_snapshot_rows": raw_snapshot_rows,
        "deduplicated_total_rows": deduplicated_total_rows,
        "total_rows": int(len(subset)),
        "avg_rows_per_hour": round(float(len(subset)) / float(span_hours), 2),
        "min_rows_per_hour": int(hourly_counts.min()) if distinct_hours == span_hours else 0,
        "max_rows_per_hour": int(hourly_counts.max()),
        "missing_per_station": missing_per_station,
        "total_failed_calls": total_failed,
        "failed_calls_by_source": failed_by_source,
    }


def format_report_markdown(report: dict[str, Any]) -> str:
    """Format the 48-hour operational metrics as a Markdown summary for ClickUp."""
    src_name = "Cloudflare R2" if report.get("source") == "r2" else "Local disk"
    lines = [
        f"### Live Vietnam Hourly Ingestion Report ({report['span_hours']}h window, source: {src_name})",
        f"- **UTC Window:** `{report['window_start_utc']}` -> `{report['window_end_exclusive_utc']}`",
        f"- **Distinct hours covered:** `{report['hours_covered']} / {report['span_hours']}` "
        f"across `{report['total_runs']}` hourly runs",
        f"- **Deduplication:** deduplicated `{report['raw_snapshot_rows']}` raw rows -> "
        f"`{report['deduplicated_total_rows']}` unique `(station_id, event_time)` rows "
        f"(`{report['total_rows']}` in requested window)",
        f"- **Rows per hour:** avg `{report['avg_rows_per_hour']}` "
        f"(min `{report['min_rows_per_hour']}`, max `{report['max_rows_per_hour']}`, "
        f"total `{report['total_rows']}` rows)",
        f"- **Failed API calls:** `{report['total_failed_calls']}` "
        f"(`{report['failed_calls_by_source']}`)",
        "",
        "| Station ID | Expected Hours | Valid PM2.5 Hours | Missing PM2.5 Hours | Missing % |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for sid, stats in report["missing_per_station"].items():
        lines.append(
            f"| `{sid}` | {stats['expected_hours']} | {stats['valid_pm25_hours']} | "
            f"{stats['missing_pm25_hours']} | {stats['missing_pct']:.2f}% |"
        )
    return "\n".join(lines)
