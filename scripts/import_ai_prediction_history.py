"""Import verified AI prediction history without inventing CPU observations."""

import argparse
import csv
import math
import re
import uuid
from datetime import datetime
from pathlib import Path

from scripts.import_policy_history import compose

COLUMNS = ("sim_time", "run_id", "policy", "delay_hours", "matched", "mae", "rmse")


def validate_history(path):
    previous = {}
    run_metadata = {}
    count = 0

    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != COLUMNS:
            raise ValueError("Expected the seven AI prediction-history columns")

        for line, row in enumerate(reader, 2):
            try:
                if None in row or any(value is None for value in row.values()):
                    raise ValueError("Wrong number of CSV fields")
                for name in ("run_id", "policy"):
                    if not row[name].strip() or row[name] != row[name].strip():
                        raise ValueError(f"Invalid {name}")

                timestamp = datetime.fromisoformat(row["sim_time"].replace("Z", "+00:00"))
                if timestamp.utcoffset() is None:
                    raise ValueError("Timestamp requires timezone")

                delay = int(row["delay_hours"])
                matched = int(row["matched"])
                if delay < 0 or matched < 0:
                    raise ValueError("Negative delay or matched count")

                for name in ("mae", "rmse"):
                    if matched == 0:
                        if row[name] != "":
                            raise ValueError("Unmatched rows require empty errors")
                    else:
                        value = float(row[name])
                        if not math.isfinite(value) or value < 0:
                            raise ValueError(f"Invalid {name}")

                run_id = row["run_id"]
                metadata = (row["policy"], delay)
                if run_id in run_metadata and run_metadata[run_id] != metadata:
                    raise ValueError("Run metadata changed")
                run_metadata[run_id] = metadata

                if run_id in previous:
                    old_time, old_matched = previous[run_id]
                    if timestamp <= old_time or matched < old_matched:
                        raise ValueError("Duplicate, unordered or decreasing history")
                previous[run_id] = timestamp, matched
                count += 1
            except (ValueError, TypeError, OverflowError) as error:
                raise ValueError(f"Line {line}: {error}") from error

    if not count:
        raise ValueError("Empty history")
    return count, len(run_metadata)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--experiment-id", required=True)
    parser.add_argument("--training-window-days", type=int, choices=(90, 365), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", args.experiment_id):
        parser.error("Invalid experiment ID")
    source = args.input.resolve()
    if not source.is_file():
        parser.error(f"File not found: {source}")
    try:
        rows, runs = validate_history(source)
    except ValueError as error:
        parser.error(str(error))

    print(
        f"Validated {rows} rows, {runs} runs; "
        f"experiment={args.experiment_id}; window={args.training_window_days}d"
    )
    if args.dry_run:
        print("Dry run: no Docker or database changes.")
        return

    remote_path = f"/tmp/ai_prediction_history_{uuid.uuid4().hex}.csv"
    sql = f"""
BEGIN;
CREATE SCHEMA IF NOT EXISTS monitoring;
CREATE TABLE IF NOT EXISTS monitoring.ai_prediction_history (
    experiment_id TEXT NOT NULL,
    training_window_days INTEGER NOT NULL CHECK (training_window_days IN (90, 365)),
    sim_time TIMESTAMPTZ NOT NULL,
    run_id TEXT NOT NULL,
    policy TEXT NOT NULL,
    delay_hours INTEGER NOT NULL CHECK (delay_hours >= 0),
    matched INTEGER NOT NULL CHECK (matched >= 0),
    mae DOUBLE PRECISION,
    rmse DOUBLE PRECISION,
    PRIMARY KEY (experiment_id, run_id, sim_time)
);
DO $guard$
BEGIN
    IF EXISTS (
        SELECT 1 FROM monitoring.ai_prediction_history
        WHERE experiment_id = '{args.experiment_id}'
          AND training_window_days <> {args.training_window_days}
    ) THEN
        RAISE EXCEPTION 'Experiment already uses a different training window';
    END IF;
END
$guard$;
CREATE TEMP TABLE ai_prediction_import (
    sim_time TIMESTAMPTZ,
    run_id TEXT,
    policy TEXT,
    delay_hours INTEGER,
    matched INTEGER,
    mae DOUBLE PRECISION,
    rmse DOUBLE PRECISION
);
COPY ai_prediction_import
FROM '{remote_path}' WITH (FORMAT CSV, HEADER TRUE, NULL '');
INSERT INTO monitoring.ai_prediction_history (
    experiment_id, training_window_days,
    sim_time, run_id, policy, delay_hours, matched, mae, rmse
)
SELECT '{args.experiment_id}', {args.training_window_days},
       sim_time, run_id, policy, delay_hours, matched, mae, rmse
FROM ai_prediction_import
ON CONFLICT (experiment_id, run_id, sim_time)
DO UPDATE SET
    policy = EXCLUDED.policy,
    delay_hours = EXCLUDED.delay_hours,
    matched = EXCLUDED.matched,
    mae = EXCLUDED.mae,
    rmse = EXCLUDED.rmse;
GRANT USAGE ON SCHEMA monitoring TO grafana_monitor;
GRANT SELECT ON monitoring.ai_prediction_history TO grafana_monitor;
COMMIT;
"""
    compose("config", "--quiet")
    compose("cp", str(source), f"postgres:{remote_path}")
    compose(
        "exec",
        "-T",
        "postgres",
        "sh",
        "-c",
        'exec psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
        input_text=sql,
    )
    compose("exec", "-T", "postgres", "rm", "-f", remote_path)
    print(f"Imported {rows} rows into monitoring.ai_prediction_history.")


if __name__ == "__main__":
    main()
