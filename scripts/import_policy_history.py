"""Import saved policy history into the monitoring schema."""

import argparse
import os
import re
import subprocess
from pathlib import Path

from dotenv import load_dotenv

from retraining.policy_history_validation import validate_history

ROOT = Path(__file__).resolve().parents[1]


def compose(*args, input_text=None):
    subprocess.run(
        ["docker", "compose", *args],
        cwd=ROOT,
        input=input_text,
        text=True,
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        type=Path,
        default=ROOT / "logs/policy-comparison/policy_history.csv",
    )
    parser.add_argument(
        "--experiment-id",
        required=True,
        help="Separate experiment identifier; existing experiments are preserved.",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,127}", args.experiment_id):
        parser.error("experiment-id must use 1-128 letters, digits, underscores or hyphens")
    source = args.input.resolve()
    if not source.is_file():
        parser.error(f"History file not found: {source}")
    try:
        row_count = validate_history(source)
    except ValueError as error:
        parser.error(str(error))
    print(f"Validated {row_count} history rows for {args.experiment_id}")
    load_dotenv(ROOT / ".env")
    password = os.getenv("REPLAY_DB_PASSWORD")
    if not password:
        parser.error("Set REPLAY_DB_PASSWORD in your local .env")
    quoted_password = "'" + password.replace("'", "''") + "'"

    sql = """
BEGIN;
CREATE SCHEMA IF NOT EXISTS monitoring;

CREATE TABLE IF NOT EXISTS monitoring.policy_history (
    experiment_id TEXT NOT NULL DEFAULT 'jan2016_policy_check',
    sim_time TIMESTAMPTZ NOT NULL,
    policy TEXT NOT NULL,
    delay_hours INTEGER NOT NULL CHECK (delay_hours >= 0),
    matched INTEGER NOT NULL CHECK (matched >= 0),
    mae DOUBLE PRECISION,
    rmse DOUBLE PRECISION,
    retrain_cpu_seconds DOUBLE PRECISION NOT NULL
        CHECK (retrain_cpu_seconds >= 0),
    training_attempts INTEGER NOT NULL CHECK (training_attempts >= 0),
    accepted_updates INTEGER NOT NULL CHECK (accepted_updates >= 0),
    PRIMARY KEY (experiment_id, sim_time, policy, delay_hours)
);

SELECT 'CREATE ROLE grafana_monitor LOGIN'
WHERE NOT EXISTS (
    SELECT FROM pg_roles WHERE rolname = 'grafana_monitor'
)
\\gexec
"""
    sql += "ALTER ROLE grafana_monitor LOGIN PASSWORD " + quoted_password + ";\n"
    sql += """
GRANT USAGE ON SCHEMA monitoring TO grafana_monitor;
GRANT SELECT ON monitoring.policy_history TO grafana_monitor;

CREATE TEMP TABLE replay_import
    (LIKE monitoring.policy_history INCLUDING DEFAULTS);
ALTER TABLE replay_import ALTER COLUMN experiment_id
    SET DEFAULT '__IMPORT_EXPERIMENT_ID__';

COPY replay_import (
    sim_time, policy, delay_hours, matched, mae, rmse,
    retrain_cpu_seconds, training_attempts, accepted_updates
)
FROM '/tmp/pm25_policy_history.csv'
WITH (FORMAT CSV, HEADER TRUE, NULL '');

INSERT INTO monitoring.policy_history
SELECT * FROM replay_import
ON CONFLICT (experiment_id, sim_time, policy, delay_hours)
DO UPDATE SET
    matched = EXCLUDED.matched,
    mae = EXCLUDED.mae,
    rmse = EXCLUDED.rmse,
    retrain_cpu_seconds = EXCLUDED.retrain_cpu_seconds,
    training_attempts = EXCLUDED.training_attempts,
    accepted_updates = EXCLUDED.accepted_updates;

COMMIT;

SELECT policy, delay_hours, COUNT(*) AS history_rows
FROM monitoring.policy_history
WHERE experiment_id = '__IMPORT_EXPERIMENT_ID__'
GROUP BY policy, delay_hours
ORDER BY delay_hours, policy;
"""
    sql = sql.replace("__IMPORT_EXPERIMENT_ID__", args.experiment_id)
    compose("config", "--quiet")
    compose("cp", str(source), "postgres:/tmp/pm25_policy_history.csv")
    compose(
        "exec",
        "-T",
        "postgres",
        "sh",
        "-c",
        'exec psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
        input_text=sql,
    )


if __name__ == "__main__":
    main()
