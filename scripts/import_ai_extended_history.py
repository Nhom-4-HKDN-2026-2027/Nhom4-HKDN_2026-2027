"""Import validated AI history with drift, outcomes and separate CPU scopes."""

import argparse
import re
import uuid
from pathlib import Path

from retraining.ai_extended_history import (
    EXTENDED_COLUMNS,
    validate_extended_history,
)
from scripts.import_policy_history import compose

COLUMN_TYPES = {
    "sim_time": "TIMESTAMPTZ",
    "policy": "TEXT",
    "delay_hours": "INTEGER",
    "matched": "BIGINT",
    "mae": "DOUBLE PRECISION",
    "rmse": "DOUBLE PRECISION",
    "retrain_cpu_seconds": "DOUBLE PRECISION",
    "training_attempts": "BIGINT",
    "accepted_updates": "BIGINT",
    "experiment_id": "TEXT",
    "execution_id": "TEXT",
    "run_id": "TEXT",
    "training_window_days": "INTEGER",
    "rejected_updates": "BIGINT",
    "failed_updates": "BIGINT",
    "candidate_evaluation_cpu_seconds": "DOUBLE PRECISION",
    "update_attempt_cpu_seconds": "DOUBLE PRECISION",
    "drift_events": "BIGINT",
}


def build_sql(remote_path):
    definitions = ",\n".join(
        f"{name} {COLUMN_TYPES[name]}" + ("" if name in {"mae", "rmse"} else " NOT NULL")
        for name in EXTENDED_COLUMNS
    )
    columns = ", ".join(EXTENDED_COLUMNS)
    updates = ",\n".join(
        f"{name} = EXCLUDED.{name}"
        for name in EXTENDED_COLUMNS
        if name not in {"experiment_id", "run_id", "sim_time"}
    )
    return f"""
BEGIN;
CREATE SCHEMA IF NOT EXISTS monitoring;
CREATE TABLE IF NOT EXISTS monitoring.ai_extended_history (
    {definitions},
    PRIMARY KEY (experiment_id, run_id, sim_time),
    UNIQUE (experiment_id, policy, delay_hours, sim_time),
    CHECK (training_window_days IN (90, 365)),
    CHECK (matched >= 0 AND delay_hours >= 0),
    CHECK (accepted_updates >= 0 AND rejected_updates >= 0 AND failed_updates >= 0),
    CHECK (training_attempts = accepted_updates + rejected_updates + failed_updates),
    CHECK (drift_events >= 0),
    CHECK (retrain_cpu_seconds >= 0),
    CHECK (candidate_evaluation_cpu_seconds >= 0),
    CHECK (update_attempt_cpu_seconds >= 0)
);
CREATE TEMP TABLE extended_import
    (LIKE monitoring.ai_extended_history INCLUDING DEFAULTS);

COPY extended_import ({columns})
FROM '{remote_path}' WITH (FORMAT CSV, HEADER TRUE, NULL '');

DO $guard$
BEGIN
    IF EXISTS (
        SELECT 1
        FROM extended_import incoming
        JOIN monitoring.ai_extended_history saved
          ON saved.experiment_id = incoming.experiment_id
        WHERE saved.training_window_days <> incoming.training_window_days
           OR (
               saved.policy = incoming.policy
               AND saved.delay_hours = incoming.delay_hours
               AND (
                   saved.run_id <> incoming.run_id
                   OR saved.execution_id <> incoming.execution_id
               )
           )
           OR (
               saved.run_id = incoming.run_id
               AND (
                   saved.policy <> incoming.policy
                   OR saved.delay_hours <> incoming.delay_hours
                   OR saved.execution_id <> incoming.execution_id
               )
           )
    ) THEN
        RAISE EXCEPTION 'Existing experiment metadata differs; use a new experiment ID';
    END IF;
END
$guard$;

INSERT INTO monitoring.ai_extended_history ({columns})
SELECT {columns} FROM extended_import
ON CONFLICT (experiment_id, run_id, sim_time)
DO UPDATE SET {updates};

GRANT USAGE ON SCHEMA monitoring TO grafana_monitor;
GRANT SELECT ON monitoring.ai_extended_history TO grafana_monitor;
COMMIT;
"""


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
        rows, runs = validate_extended_history(
            source,
            experiment_id=args.experiment_id,
            training_window_days=args.training_window_days,
        )
    except ValueError as error:
        parser.error(str(error))

    print(f"Validated {rows} rows, {runs} runs; experiment={args.experiment_id}")
    if args.dry_run:
        print("Dry run: no Docker or database changes.")
        return

    remote_path = f"/tmp/ai_extended_{uuid.uuid4().hex}.csv"
    compose("config", "--quiet")
    compose("cp", str(source), f"postgres:{remote_path}")
    compose(
        "exec",
        "-T",
        "postgres",
        "sh",
        "-c",
        'exec psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
        input_text=build_sql(remote_path),
    )
    compose("exec", "-T", "postgres", "rm", "-f", remote_path)
    print(f"Imported {rows} rows into monitoring.ai_extended_history.")


if __name__ == "__main__":
    main()
