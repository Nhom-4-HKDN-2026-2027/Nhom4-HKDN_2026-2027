"""Validate #89's combined table and optionally load one isolated local snapshot."""

import argparse
import csv
import hashlib
import itertools
import math
import subprocess
from pathlib import Path

from scripts.start_sprint4 import REPO_ROOT, compose_prefix

POLICIES = ("No update", "Weekly", "Drift-triggered", "Periodic + drift", "Error-threshold")
QUARTERS = tuple(f"2016_q{i}" for i in range(1, 5))
DELAYS = (0, 24, 72)
HEADER = (
    "Quarter",
    "Delay",
    "Policy",
    "Samples",
    "MAE",
    "Pers. MAE",
    "MAE gain vs. Pers.",
    "MAE gain vs. No update",
)


def parse_table(text):
    rows = {}
    counts = {}
    baselines = {}
    width = 0
    for line in text.splitlines():
        if not line.startswith("|"):
            if rows:
                break
            continue
        cells = [c.strip().strip("`") for c in line.strip("|").split("|")]
        if cells[:3] == ["Quarter", "Delay", "Policy"]:
            if (
                tuple(cells[:8]) != HEADER
                or cells[11:-2] not in (["Retrains"], ["Retrains", "Accepted"])
                or cells[-2:] != ["Total CPU (s)", "MAE gain / CPU (s)"]
            ):
                raise ValueError("Unexpected #89 table columns")
            width = len(cells)
            continue
        if not width or cells[0].startswith((":", "-")):
            continue
        if len(cells) != width:
            raise ValueError("Malformed result row")
        q, delay, policy = cells[:3]
        if delay not in {"0h", "24h", "72h"}:
            raise ValueError("Unexpected delay")
        key = (q, int(delay[:-1]), policy)
        n = int(cells[3].replace(",", ""))
        if cells[3] not in (str(n), f"{n:,}"):
            raise ValueError("Invalid sample count")
        mae, pers, gain, vs_no = map(float, cells[4:8])
        runs, cpu = int(cells[11]), float(cells[-2])
        if width == 15 and not 0 <= int(cells[12]) <= runs:
            raise ValueError(f"Invalid accepted count: {key}")
        if (
            key in rows
            or n <= 0
            or n != counts.setdefault(q, n)
            or pers != baselines.setdefault(q, pers)
        ):
            raise ValueError(f"Duplicate or unpaired result: {key}")
        if (
            not all(map(math.isfinite, (mae, pers, gain, vs_no, cpu)))
            or min(mae, pers, runs, cpu) < 0
        ):
            raise ValueError(f"Invalid metrics: {key}")
        if abs(pers - mae - gain) > 0.00016:
            raise ValueError("Inconsistent persistence gain")
        rows[key] = (n, mae, pers, gain, vs_no, runs, cpu)
    if set(rows) != set(itertools.product(QUARTERS, DELAYS, POLICIES)):
        raise ValueError("Expected exactly four quarters x three delays x five policies")
    for (q, d, _), values in rows.items():
        if abs(rows[q, d, "No update"][1] - values[1] - values[4]) > 0.00016:
            raise ValueError("Inconsistent no-update gain")
    return rows


def check_summary(rows, summary):
    fields = (
        "n_scored",
        "mae",
        "persistence_mae",
        "mae_gain_vs_persistence",
        "mae_gain_vs_no_update",
        "retrain_count",
        "total_cpu_seconds",
    )
    seen = set()
    mismatches = []
    reader = csv.DictReader(summary, strict=True)
    header = reader.fieldnames or []
    required = {"window", "label_delay_hours", "policy", *fields}
    if len(set(header)) != len(header) or not required.issubset(header):
        raise ValueError("Missing or duplicate summary columns")
    for record in reader:
        if None in record or None in record.values():
            raise ValueError(f"Malformed summary row {reader.line_num}")
        key = (record["window"], int(record["label_delay_hours"]), record["policy"])
        if key in seen or key not in rows:
            raise ValueError(f"Duplicate or unexpected summary row: {key}")
        seen.add(key)
        for field, expected, tolerance in zip(
            fields, rows[key], (0, 0.00005, 0.00005, 0.00005, 0.00005, 0, 0.005), strict=True
        ):
            value = float(record[field])
            if not math.isfinite(value) or ("gain" not in field and value < 0):
                raise ValueError(f"Invalid summary metric: {key} {field}")
            if not math.isclose(value, expected, rel_tol=0, abs_tol=tolerance):
                mismatches.append(f"{key} {field}: summary={record[field]}, report={expected}")
    if seen != rows.keys():
        raise ValueError(f"Missing summary rows: {len(rows.keys() - seen)}")
    if mismatches:
        raise ValueError(f"{len(mismatches)} conflicting metrics. First mismatch: {mismatches[0]}")


def load(rows, digest, project=None):
    prefix = compose_prefix(project)
    payload = "".join(
        "\t".join(map(str, (*key, *values, digest))) + "\n" for key, values in rows.items()
    )
    sql = (
        r"""
BEGIN;
CREATE SCHEMA IF NOT EXISTS monitoring;
CREATE TABLE IF NOT EXISTS monitoring.s4_quarters (
 quarter text, delay_hours integer, policy text, samples integer,
 mae numeric, persistence_mae numeric, gain numeric, gain_vs_static numeric,
 retrains integer, cpu_seconds numeric, source_sha256 text,
 PRIMARY KEY (quarter,delay_hours,policy)
);
\getenv password REPLAY_DB_PASSWORD
SELECT format('CREATE ROLE grafana_monitor LOGIN PASSWORD %L', :'password')
WHERE NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname='grafana_monitor') \gexec
GRANT USAGE ON SCHEMA monitoring TO grafana_monitor;
GRANT SELECT ON monitoring.s4_quarters TO grafana_monitor;
DELETE FROM monitoring.s4_quarters;
COPY monitoring.s4_quarters FROM STDIN;
"""
        + payload
        + "\\.\nCOMMIT;\n"
    )
    subprocess.run(
        [
            *prefix,
            "exec",
            "-T",
            "postgres",
            "sh",
            "-c",
            'exec psql -X -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"',
        ],
        cwd=REPO_ROOT,
        input=sql.encode(),
        check=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument(
        "--summary", type=Path, help="Cross-check metrics_summary.csv before loading"
    )
    parser.add_argument("--project", help="Compose project (default COMPOSE_PROJECT_NAME)")
    parser.add_argument("--load-local", action="store_true")
    args = parser.parse_args()
    if args.load_local and not args.summary:
        parser.error("--load-local requires --summary from the matching policy run")
    data = args.report.read_bytes()
    rows = parse_table(data.decode("utf-8-sig"))
    if args.summary:
        with args.summary.open(encoding="utf-8-sig", newline="") as summary:
            check_summary(rows, summary)
    digest = hashlib.sha256(data).hexdigest()
    print(
        len(rows), "runs,", sum(rows[q, 0, "Weekly"][0] for q in QUARTERS), "station-hours", digest
    )
    if args.load_local:
        load(rows, digest, args.project)


if __name__ == "__main__":
    main()
